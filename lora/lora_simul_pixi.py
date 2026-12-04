"""Evaluate a standard LoRA SmolVLA checkpoint in LIBERO/MuJoCo."""

import argparse
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import eval_policy_all
from peft import PeftModel

if platform.system() != "Darwin":
    os.environ.setdefault("MUJOCO_GL", "egl")


BASE_MODEL = "HuggingFaceVLA/smolvla_libero"
REQUIRED = (
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors",
    "lora_adapter/adapter_config.json",
)


def validate_checkpoint(path):
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if not any(
        (path / "lora_adapter" / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        missing.append("lora_adapter/adapter_model.safetensors or .bin")
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint {path}: {missing}")
    return path


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / "config.json").exists() or path.name.startswith("step_"):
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


def restore_extra(policy, state, torch):
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty model state dictionary")
    current = policy.state_dict()
    bad = [
        k
        for k, v in state.items()
        if k not in current or not torch.is_tensor(v) or v.shape != current[k].shape
    ]
    if bad:
        raise ValueError(f"Incompatible model weights: {bad[:20]}")
    policy.load_state_dict(state, strict=False)
    print(f"Restored {len(state)} additional model tensors")


def inspect_training_state(policy, checkpoint, torch, adapter_only):
    path = checkpoint / "training_state.pt"
    if not path.exists():
        if not adapter_only:
            raise FileNotFoundError(
                "No training_state.pt; use --adapter-only only if all other weights were frozen"
            )
        return
    # Only load a trusted local training checkpoint. RNG state can require pickle.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError("Unexpected training_state.pt format")
    print("Training state keys:", sorted(map(str, state)))
    candidates = (
        "model_state_dict",
        "model",
        "state_dict",
        "trainable_weights",
        "trainable_state_dict",
        "non_lora_state_dict",
        "other_trainable_weights",
        "non_lora_trainable",
        "non_lora_weights",
        "non_lora_trainable_state_dict",
        "policy_state_dict",
        "policy",
    )
    found = [k for k in candidates if k in state]
    if len(found) > 1:
        raise ValueError(f"Ambiguous model states in training_state.pt: {found}")
    if found:
        restore_extra(policy, state[found[0]], torch)
    elif not adapter_only:
        raise RuntimeError(
            "No recognized model weights in training_state.pt. "
            "Inspect the printed keys. If training froze every non-adapter "
            "parameter, rerun with --adapter-only. Otherwise recover those weights."
        )
    else:
        print(
            "Explicit adapter-only evaluation; assuming all other weights were frozen."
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


def _to_bool0(val) -> bool:
    if isinstance(val, (list, tuple, np.ndarray)):
        return bool(val[0])
    if torch.is_tensor(val):
        return bool(val.reshape(-1)[0].item())
    return bool(val)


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
            # something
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


# def install_progress(envs):
#     monitors = {}
#     for suite, tasks in envs.items():
#         for task_id, vec in tasks.items():
#             if len(vec.envs) != 1:
#                 raise RuntimeError("SSR currently requires one synchronous environment")
#             monitor = GoalProgress(vec.envs[0])
#             # Vector resets mark rollout boundaries; internal LIBERO resets do not.
#             original_reset = vec.reset

#             def reset(*args, _original=original_reset, _monitor=monitor, **kwargs):
#                 _monitor.finish()
#                 return _original(*args, **kwargs)

#             vec.reset = reset
#             monitors[(suite, task_id)] = monitor
#     return monitors


# def summarize_progress(monitors, expected):
#     tasks = []
#     for (suite, task_id), monitor in monitors.items():
#         monitor.finish()
#         episodes = monitor.episodes
#         if len(episodes) != expected:
#             raise RuntimeError(
#                 f"{suite}/{task_id}: captured {len(episodes)} episodes, expected {expected}"
#             )
#         tasks.append(
#             {
#                 "suite": suite,
#                 "task_id": task_id,
#                 "n_episodes": len(episodes),
#                 "pc_ssr": 100 * sum(e["score"] for e in episodes) / len(episodes),
#                 "episodes": episodes,
#             }
#         )
#     all_episodes = [e for task in tasks for e in task["episodes"]]
#     if not all_episodes:
#         raise RuntimeError("No SSR episodes captured")
#     return {
#         "definition": "final-state fraction of satisfied conjunctive BDDL goal predicates",
#         "pc_ssr": 100 * sum(e["score"] for e in all_episodes) / len(all_episodes),
#         "pc_success": 100 * sum(e["success"] for e in all_episodes) / len(all_episodes),
#         "n_episodes": len(all_episodes),
#         "tasks": tasks,
#     }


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
    p.add_argument(
        "--adapter-only",
        action="store_true",
        help="Confirm that all non-adapter weights were frozen if no model tensors are saved in training_state.pt",
    )
    args = p.parse_args()
    if args.episodes < 1 or args.max_videos < 0 or args.start_seed < 0:
        p.error(
            "episodes must be positive; max-videos and start-seed must be nonnegative"
        )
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
    print(f"Checkpoint: {checkpoint}; device: {device}")
    cfg = SmolVLAConfig.from_pretrained(str(checkpoint))
    cfg.device = device
    adapter = checkpoint / "lora_adapter"
    with (adapter / "adapter_config.json").open() as f:
        adapter_cfg = json.load(f)
    if adapter_cfg.get("peft_type") != "LORA":
        raise ValueError("This evaluator expects a standard PEFT LoRA adapter")
    policy = SmolVLAPolicy.from_pretrained(args.model_id, config=cfg, strict=True)
    policy.model.vlm_with_expert = PeftModel.from_pretrained(
        policy.model.vlm_with_expert, str(adapter), is_trainable=False
    )
    inspect_training_state(policy, checkpoint, torch, args.adapter_only)
    policy.to(device).eval()
    policy.requires_grad_(False)
    # Preserve checkpoint transforms and normalization; change only inference device.
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    env_cfg = LiberoEnvConfig(
        task=args.task,
        task_ids=ids,
        init_states=True,
        hard_reset=not args.soft_reset,
        control_mode=args.control_mode,
    )
    env_pre, env_post = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy.config
    )
    out = (
        args.output_dir
        or Path("eval_logs") / checkpoint.parent.name / checkpoint.name / args.task
    )
    out.mkdir(parents=True, exist_ok=True)
    videos = out / "videos"
    videos.mkdir(exist_ok=True)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    monitors = install_progress(envs)
    try:
        with torch.no_grad():
            info = eval_policy_all(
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
        if abs(progress["pc_success"] - info["overall"]["pc_success"]) > 1e-5:
            raise RuntimeError("SSR rollout success counts disagree with LeRobot SR")
        info["soft_success"] = progress
        info["overall"]["pc_ssr"] = progress["pc_ssr"]
    finally:
        for monitor in monitors.values():
            monitor.close()
        for tasks in envs.values():
            for env in tasks.values():
                env.close()

    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Cannot serialize {type(obj)}")

    info["evaluation_config"] = {
        **vars(args),
        "checkpoint": str(checkpoint),
        "device": device,
    }
    with (out / "eval_info.json").open("w") as f:
        json.dump(info, f, indent=2, default=encode)
    print(json.dumps(info["overall"], indent=2, default=encode))
    print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
    print(f"Overall SSR: {info['overall']['pc_ssr']:.2f}%")
    print(f"Results: {out / 'eval_info.json'}")


if __name__ == "__main__":
    main()
