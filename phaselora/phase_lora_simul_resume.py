"""Evaluate a PhaseLoRA SmolVLA checkpoint in LIBERO/MuJoCo."""

import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
import platform
import random
import signal
import tempfile
from dataclasses import asdict
from pathlib import Path

if platform.system() != "Darwin":
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import eval_policy_all

try:
    from .train_phase_lora import load_phase_lora_checkpoint
except ImportError:
    from train_phase_lora import load_phase_lora_checkpoint


BASE_MODEL = "HuggingFaceVLA/smolvla_libero"
REQUIRED = (
    "config.json",
    "phase_lora.pt",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
)


def validate_checkpoint(path: Path) -> Path:
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete PhaseLoRA checkpoint {path}: {missing}")
    return path


def resolve_checkpoint(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.name == "phase_lora.pt":
        path = path.parent
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (
        (path / "phase_lora.pt").exists()
        or (path / "config.json").exists()
        or path.name.startswith("step_")
    ):
        return validate_checkpoint(path)
    steps = sorted(
        (
            p
            for p in path.iterdir()
            if p.is_dir() and p.name.startswith("step_") and p.name[5:].isdigit()
        ),
        key=lambda p: int(p.name[5:]),
    )
    if not steps:
        raise FileNotFoundError(f"No step_* checkpoints in {path}")
    return validate_checkpoint(steps[-1])


def has_device_processor(processor_json: Path) -> bool:
    with processor_json.open() as f:
        spec = json.load(f)
    return any(
        step.get("registry_name") == "device_processor"
        for step in spec.get("steps", [])
    )


def _get_sub_envs(vec):
    if hasattr(vec, "envs"):
        return vec.envs
    if hasattr(vec, "_envs"):
        return vec._envs
    raise RuntimeError(
        f"Unsupported vector env {type(vec).__name__}: expected 'envs' or '_envs'"
    )


def _find_bddl_domain(env):
    seen = set()
    stack = [env]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if hasattr(obj, "parsed_problem") and hasattr(obj, "_eval_predicate"):
            return obj
        for attr in ("unwrapped", "_env", "env", "_sim", "sim"):
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                stack.append(child)
    raise RuntimeError(
        f"Could not locate LIBERO BDDL domain inside {type(env).__name__}"
    )


def _to_bool0(val) -> bool:
    if isinstance(val, (list, tuple, np.ndarray)):
        return bool(val[0])
    if torch.is_tensor(val):
        return bool(val.reshape(-1)[0].item())
    return bool(val)


def _extract_success(info) -> bool:
    if isinstance(info, (list, tuple)) and len(info) > 0:
        info = info[0]
    if isinstance(info, dict):
        fi = info.get("final_info")
        if isinstance(fi, dict) and "is_success" in fi:
            return _to_bool0(fi["is_success"])
        if isinstance(fi, (list, tuple, np.ndarray)) and len(fi) > 0:
            first = fi[0]
            if isinstance(first, dict) and "is_success" in first:
                return _to_bool0(first["is_success"])
        if "is_success" in info:
            return _to_bool0(info["is_success"])
    raise RuntimeError(
        f"Could not extract is_success from step info: "
        f"{list(info.keys()) if isinstance(info, dict) else type(info).__name__}"
    )


class GoalProgress:
    """Record final-state goal satisfaction across SyncVectorEnv and LocalVectorEnv."""

    def __init__(self, vec):
        self.vec = vec
        self.episodes = []
        self.active = None
        self.last = None
        self.domain = None
        self.original = None
        self.had_override = False
        self.override = None
        self.reset_original = vec.reset
        self.step_original = vec.step
        vec.reset = self.reset
        vec.step = self.step

    def attach(self):
        # LeRobot LiberoEnv -> LIBERO OffScreenRenderEnv -> BDDL domain.

        sub_envs = _get_sub_envs(self.vec)
        if not sub_envs or sub_envs[0] is None:
            return
        if len(sub_envs) != 1:
            raise RuntimeError("SSR currently requires one synchronous environment")
        domain = _find_bddl_domain(sub_envs[0])
        if domain is self.domain:
            return
        self.detach()
        self.domain = domain
        self.original = domain.step
        self.had_override = "step" in vars(domain)
        self.override = vars(domain).get("step")

        def capture(action):
            result = self.original(action)
            goals = domain.parsed_problem["goal_state"]
            if not goals:
                raise RuntimeError("SSR requires nonempty conjunctive BDDL goals")
            satisfied = [bool(domain._eval_predicate(goal)) for goal in goals]
            if self.last is None:
                self.last = {
                    "goals": [list(goal) for goal in goals],
                    "satisfied": satisfied,
                    "score": sum(satisfied) / len(goals),
                }
            return result

        domain.step = capture

    def detach(self):
        if self.domain is not None:
            if self.had_override:
                self.domain.step = self.override
            else:
                del self.domain.step
            self.domain = None

    def reset(self, *args, **kwargs):
        self.finish()
        result = self.reset_original(*args, **kwargs)
        self.attach()
        return result

    def step(self, action):
        self.attach()
        self.last = None
        result = self.step_original(action)
        if self.last is None:
            # LocalVectorEnv keeps finished sub-envs frozen until the next reset().
            done = _to_bool0(result[2]) or _to_bool0(result[3])
            if self.active is not None and done:
                return result
            raise RuntimeError("SSR hook did not observe a simulator action")
        self.active = self.last.copy()
        self.active["success"] = _extract_success(result[4])
        if self.active["success"] != all(self.active["satisfied"]):
            raise RuntimeError("LIBERO success disagrees with BDDL goal conjunction")
        return result

    def finish(self):
        if self.active is not None:
            self.episodes.append(self.active)
            self.active = None

    def close(self):
        self.detach()
        self.vec.reset = self.reset_original
        self.vec.step = self.step_original


def install_progress(envs):
    monitors = {}
    for suite, tasks in envs.items():
        for task_id, vec in tasks.items():
            num_envs = getattr(vec, "num_envs", None)
            if num_envs is None:
                fns = getattr(vec, "_env_fns", None)
                if fns is not None:
                    num_envs = len(fns)
                else:
                    sub_envs = _get_sub_envs(vec)
                    num_envs = len(sub_envs) if sub_envs else 0
            if num_envs != 1:
                raise RuntimeError("SSR currently requires one synchronous environment")
            # something breaks
            monitors[(suite, task_id)] = GoalProgress(vec)
    return monitors


def summarize_progress(monitors, expected):
    tasks = []
    for (suite, task_id), monitor in monitors.items():
        monitor.finish()
        episodes = monitor.episodes
        if len(episodes) != expected:
            raise RuntimeError(
                f"{suite}/{task_id}: captured {len(episodes)} episodes, expected {expected}"
            )
        tasks.append(
            {
                "suite": suite,
                "task_id": task_id,
                "n_episodes": len(episodes),
                "pc_ssr": 100 * sum(e["score"] for e in episodes) / len(episodes),
                "episodes": episodes,
            }
        )
    all_episodes = [e for task in tasks for e in task["episodes"]]
    if not all_episodes:
        raise RuntimeError("No SSR episodes captured")
    return {
        "definition": "final-state fraction of satisfied conjunctive BDDL goal predicates",
        "pc_ssr": 100 * sum(e["score"] for e in all_episodes) / len(all_episodes),
        "pc_success": 100 * sum(e["success"] for e in all_episodes) / len(all_episodes),
        "n_episodes": len(all_episodes),
        "tasks": tasks,
    }


STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True
    print(f"Signal {signum}: stop after current task if time permits", flush=True)


def encode(obj):
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Cannot serialize {type(obj)}")


def atomic_json(path, data):
    # Same-directory temporary file and atomic rename; never expose partial JSON.
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, default=encode, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def checkpoint_digest(checkpoint):
    h = hashlib.sha256()
    for path in sorted(checkpoint.rglob("*")):
        if not path.is_file():
            continue
        h.update(str(path.relative_to(checkpoint)).encode() + b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def aggregate(results):
    rows = [r["overall"] for r in results]
    n = sum(r["n_episodes"] for r in rows)
    successes = sum(
        sum(bool(e["success"]) for e in r["soft_success"]["tasks"][0]["episodes"])
        for r in results
    )
    if not n:
        return {
            "n_episodes": 0,
            "n_success": 0,
            "pc_success": None,
            "pc_soft_success": None,
            "pc_ssr": None,
        }
    p = successes / n
    z = 1.959963984540054
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    result = dict(
        n_episodes=n,
        n_success=successes,
        pc_success=100 * p,
        pc_success_ci95=[100 * max(0, center - half), 100 * min(1, center + half)],
    )
    for key in ("avg_sum_reward", "avg_max_reward", "pc_soft_success"):
        result[key] = sum(r[key] * r["n_episodes"] for r in rows) / n
    result["pc_ssr"] = result["pc_soft_success"]
    result["eval_s"] = sum(r["eval_s"] for r in rows)
    result["eval_ep_s"] = result["eval_s"] / n
    for key in ("video_paths", "predicted_video_paths"):
        result[key] = [v for r in rows for v in r.get(key, [])]
    return result


def save_progress(out, manifest, completed):
    keys = [tuple(k) for k in manifest["tasks"]]
    results = [completed[k] for k in keys if k in completed]
    info = {
        "evaluation_config": manifest,
        "complete": len(results) == len(keys),
        "completed_tasks": len(results),
        "total_tasks": len(keys),
        "pending_tasks": [list(k) for k in keys if k not in completed],
        "ssr_definition": "Mean fraction of BDDL goal predicates satisfied after the final policy action, multiplied by 100.",
        "per_task": [t for r in results for t in r["per_task"]],
        "per_group": {
            suite: aggregate(
                [completed[k] for k in keys if k[0] == suite and k in completed]
            )
            for suite in dict.fromkeys(k[0] for k in keys)
        },
        "overall": aggregate(results),
    }
    info["soft_success"] = {
        "definition": "final-state fraction of satisfied conjunctive BDDL goal predicates",
        "pc_ssr": info["overall"]["pc_ssr"],
        "pc_success": info["overall"]["pc_success"],
        "n_episodes": info["overall"]["n_episodes"],
        "tasks": [t for r in results for t in r["soft_success"]["tasks"]],
    }
    atomic_json(out / "evaluation_progress.json", info)
    if info["complete"]:
        atomic_json(out / "eval_info.json", info)
    print(
        f"Progress: {len(results)}/{len(keys)} tasks; {info['overall']['n_episodes']} episodes",
        flush=True,
    )
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--model-id", default=BASE_MODEL)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--task", default="libero_spatial")
    p.add_argument("--task-ids", default="all")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--start-seed", type=int, default=42)
    p.add_argument("--max-videos", type=int, default=2)
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--control-mode", choices=["relative", "absolute"], default="relative"
    )
    p.add_argument("--soft-reset", action="store_true")
    # the model needs its actions, its stored in the po
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Optional override for replanning horizon (defaults to checkpoint PhaseLoRAConfig)",
    )
    args = p.parse_args()

    if args.episodes < 1 or args.max_videos < 0 or args.start_seed < 0:
        p.error(
            "episodes must be positive; max-videos and start-seed must be nonnegative"
        )
    if args.n_action_steps is not None and args.n_action_steps < 1:
        p.error("n-action-steps must be positive")
    try:
        ids = (
            None
            if args.task_ids == "all"
            else [int(x) for x in args.task_ids.split(",")]
        )
        if ids is not None and (
            not ids or len(set(ids)) != len(ids) or any(x < 0 or x > 9 for x in ids)
        ):
            raise ValueError
    except ValueError:
        p.error("task-ids must be all or unique comma-separated IDs 0 through 9")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    checkpoint = resolve_checkpoint(args.checkpoint)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")

    random.seed(args.start_seed)
    np.random.seed(args.start_seed)
    torch.manual_seed(args.start_seed)

    model_id = args.model_id
    if model_id is None:
        phase_ckpt = torch.load(
            checkpoint / "phase_lora.pt", map_location="cpu", weights_only=True
        )
        model_id = phase_ckpt.get("base_model_id") or BASE_MODEL
        del phase_ckpt
    print(f"Checkpoint: {checkpoint}; base model: {model_id}; device: {device}")

    cfg = SmolVLAConfig.from_pretrained(str(checkpoint))
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(model_id, config=cfg, strict=True)
    phase_cfg = load_phase_lora_checkpoint(
        policy, checkpoint, device=torch.device(device)
    )

    if args.n_action_steps is not None:
        policy.config.n_action_steps = args.n_action_steps
        if policy.model.config is not policy.config:
            policy.model.config.n_action_steps = args.n_action_steps

    policy.to(device).eval()
    policy.requires_grad_(False)
    policy.reset()

    post_overrides = (
        {"device_processor": {"device": "cpu"}}
        if has_device_processor(checkpoint / "policy_postprocessor.json")
        else None
    )
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides=post_overrides,
    )

    suites = [x.strip() for x in args.task.split(",")]
    if len(set(suites)) != len(suites) or any(
        x not in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        for x in suites
    ):
        p.error("Use unique supported LIBERO suites")
    task_keys = [
        (suite, tid) for suite in suites for tid in (range(10) if ids is None else ids)
    ]
    out = (
        args.output_dir
        or Path("eval_logs") / checkpoint.parent.name / checkpoint.name / args.task
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".evaluation.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another evaluator is using this output directory")
    # Keep lock open for the lifetime of main.
    task_dir = out / "task_results"
    task_dir.mkdir(exist_ok=True)
    videos = out / "videos"
    videos.mkdir(exist_ok=True)
    from importlib.metadata import PackageNotFoundError, version

    def installed_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    manifest = {
        "schema": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "model_id": model_id,
        "tasks": [list(k) for k in task_keys],
        "episodes": args.episodes,
        "start_seed": args.start_seed,
        "max_videos": args.max_videos,
        "control_mode": args.control_mode,
        "quantization": "none",
        "device": device,
        "soft_reset": args.soft_reset,
        "n_action_steps": policy.config.n_action_steps,
        "phase_lora_config": json.loads(json.dumps(asdict(phase_cfg))),
        "seed_protocol": "reset Python, NumPy and Torch RNG to start_seed per task",
        "versions": {
            name: installed_version(name)
            for name in ("lerobot", "torch", "peft", "transformers", "hf-libero")
        },
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError(
                "Resume settings/checkpoint differ; choose a new output directory"
            )
    else:
        if (
            any(task_dir.glob("*.json"))
            or (out / "eval_info.json").exists()
            or (out / "evaluation_progress.json").exists()
        ):
            raise RuntimeError(
                "Existing results without manifest; choose a new output directory"
            )
        atomic_json(manifest_path, manifest)
    completed = {}
    for suite, tid in task_keys:
        path = task_dir / f"{suite}_{tid}.json"
        if path.exists():
            result = json.loads(path.read_text())
            task = result["per_task"][0]
            if (
                (task["task_group"], task["task_id"]) != (suite, tid)
                or len(result["per_task"]) != 1
                or result["overall"]["n_episodes"] != args.episodes
            ):
                raise RuntimeError(f"Invalid saved task: {path}")
            soft = result["soft_success"]["tasks"]
            if (
                len(soft) != 1
                or (soft[0]["suite"], soft[0]["task_id"]) != (suite, tid)
                or len(soft[0]["episodes"]) != args.episodes
            ):
                raise RuntimeError(f"Invalid saved SSR task: {path}")
            completed[(suite, tid)] = result
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    info = save_progress(out, manifest, completed)
    if info["complete"]:
        print("Evaluation already complete; no rollouts needed.")
        return

    for suite, tid in task_keys:
        if STOP:
            break
        if (suite, tid) in completed:
            print(f"Skipping completed task: {suite}/{tid}", flush=True)
            continue
        random.seed(args.start_seed)
        np.random.seed(args.start_seed)
        torch.manual_seed(args.start_seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.start_seed)
        policy.reset()
        env_kwargs = dict(
            task=suite, task_ids=[tid], init_states=True, control_mode=args.control_mode
        )
        if "hard_reset" in inspect.signature(LiberoEnvConfig).parameters:
            env_kwargs["hard_reset"] = not args.soft_reset
        elif args.soft_reset:
            raise RuntimeError("This LeRobot version does not expose hard_reset")
        env_cfg = LiberoEnvConfig(**env_kwargs)
        env_pre, env_post = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config
        )
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
        monitors = {}
        try:
            monitors = install_progress(envs)
            if set(monitors) != {(suite, tid)}:
                raise RuntimeError(f"Unexpected simulator tasks: {list(monitors)}")
            with torch.no_grad():
                result = eval_policy_all(
                    envs=envs,
                    policy=policy,
                    env_preprocessor=env_pre,
                    env_postprocessor=env_post,
                    preprocessor=pre,
                    postprocessor=post,
                    n_episodes=args.episodes,
                    max_episodes_rendered=args.max_videos,
                    videos_dir=videos,
                    start_seed=args.start_seed,
                )
            progress = summarize_progress(monitors, args.episodes)
            if abs(progress["pc_success"] - result["overall"]["pc_success"]) > 1e-5:
                raise RuntimeError(
                    "SSR rollout success counts disagree with LeRobot SR"
                )
            result["soft_success"] = progress
            result["overall"]["pc_ssr"] = progress["pc_ssr"]
            result["overall"]["pc_soft_success"] = progress["pc_ssr"]
            for row in result["per_task"]:
                row["metrics"]["pc_soft_success"] = progress["pc_ssr"]
                row["metrics"]["pc_ssr"] = progress["pc_ssr"]
            atomic_json(task_dir / f"{suite}_{tid}.json", result)
            completed[(suite, tid)] = result
            info = save_progress(out, manifest, completed)
        finally:
            for monitor in monitors.values():
                monitor.close()
            for tasks in envs.values():
                for env in tasks.values():
                    env.close()
    if info["complete"]:
        print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
        print(f"Overall SSR: {info['overall']['pc_ssr']:.2f}%")
        print(f"Results: {out / 'eval_info.json'}")
    else:
        print(
            "Interrupted: completed tasks saved. Resubmit the same command to resume.",
            flush=True,
        )
        raise SystemExit(75)


if __name__ == "__main__":
    main()
