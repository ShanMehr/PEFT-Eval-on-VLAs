"""Evaluate an NF4 QLoRA SmolVLA checkpoint in LIBERO/MuJoCo."""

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
from pathlib import Path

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
    "trainable_heads.pt",
    "tokenizer/tokenizer_config.json",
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


TRAINABLE_HEAD_PREFIXES = (
    "model.state_proj",
    "model.action_in_proj",
    "model.action_out_proj",
    "model.action_time_mlp_in",
    "model.action_time_mlp_out",
)


def replace_linear_with_4bit(module, skip_prefixes, prefix=""):
    import bitsandbytes as bnb
    from torch import nn

    count = 0
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if any(full_name.startswith(p) for p in skip_prefixes):
            continue

        if isinstance(child, nn.Linear):
            in_features = child.in_features
            out_features = child.out_features
            has_bias = child.bias is not None
            quant_storage = child.weight.dtype

            newly_quantized_layer = bnb.nn.Linear4bit(
                input_features=in_features,
                output_features=out_features,
                bias=has_bias,
                compute_dtype=child.weight.dtype,
                quant_type="nf4",
                quant_storage=quant_storage,
            )

            newly_quantized_layer.weight = bnb.nn.Params4bit(
                child.weight.detach().clone(),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
                quant_storage=quant_storage,
            )

            if has_bias:
                newly_quantized_layer.bias = nn.Parameter(
                    child.bias.detach().clone(),
                    requires_grad=child.bias.requires_grad,
                )

            setattr(module, name, newly_quantized_layer)
            count += 1
        else:
            count += replace_linear_with_4bit(child, skip_prefixes, full_name)
    return count


def restore_heads(policy, checkpoint, torch):
    state = torch.load(
        checkpoint / "trainable_heads.pt", map_location="cpu", weights_only=True
    )
    expected = {
        f"{prefix}.{suffix}"
        for prefix in TRAINABLE_HEAD_PREFIXES
        for suffix in ("weight", "bias")
    }
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError(
            "trainable_heads.pt must contain exactly the ten expected tensors"
        )
    params = dict(policy.named_parameters())
    for key in sorted(expected):
        value = state[key]
        if (
            key not in params
            or not torch.is_tensor(value)
            or value.shape != params[key].shape
            or value.dtype != torch.bfloat16
        ):
            raise ValueError(f"Incompatible BF16 head tensor: {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite head tensor: {key}")
    # Cast before copying: load_state_dict alone would silently cast to FP32.
    with torch.no_grad():
        for key in sorted(expected):
            params[key].data = params[key].data.to(torch.bfloat16)
            params[key].copy_(state[key])
    print(f"Restored {len(expected)} BF16 head tensors")


def goal_snapshot(raw_env):
    """Read BDDL goal predicates from the live LIBERO task domain."""
    domain = raw_env.env
    goals = domain.parsed_problem["goal_state"]
    if not goals:
        raise RuntimeError("LIBERO task has no goal predicates; SSR undefined")
    predicates = [
        dict(predicate=list(goal), satisfied=bool(domain._eval_predicate(goal)))
        for goal in goals
    ]
    return {
        "predicates": predicates,
        "soft_success": sum(p["satisfied"] for p in predicates) / len(predicates),
    }


def install_ssr_tracker(vec):
    """Track final action state before LeRobot 0.4.4 performs internal reset."""
    if vec.num_envs != 1 or getattr(vec, "use_async_envs", False):
        raise RuntimeError(
            "SSR tracker requires a synchronous single-environment rollout"
        )
    inner = getattr(vec, "envs", None)
    if inner is None:
        inner = getattr(vec, "_envs", None)
    if inner is None or len(inner) != 1:
        raise RuntimeError("Cannot access underlying LIBERO environment")
    env = inner[0].unwrapped
    original_step = env.step
    episodes = []
    steps = 0
    horizon = int(env._max_episode_steps)

    def tracked_step(action):
        nonlocal steps
        raw = env._env
        raw_step = raw.step
        snapshots = []

        def capture_step(*args, **kwargs):
            result = raw_step(*args, **kwargs)
            # The first raw step is the policy action. Later calls can be
            # reset warm-up actions and must not overwrite its state.
            if not snapshots:
                snapshots.append(goal_snapshot(raw))
            return result

        raw.step = capture_step
        try:
            result = original_step(action)
        finally:
            raw.step = raw_step
        if len(snapshots) != 1:
            raise RuntimeError("Could not capture LIBERO action state for SSR")
        _, _, terminated, truncated, info = result
        steps += 1
        if terminated or truncated or steps >= horizon:
            record = snapshots[0]
            record["episode_ix"] = len(episodes)
            record["steps"] = steps
            record["success"] = bool(info.get("is_success", False))
            if record["success"] != (record["soft_success"] == 1.0):
                raise RuntimeError("LIBERO success disagrees with goal predicates")
            episodes.append(record)
            steps = 0
        return result

    env.step = tracked_step
    return episodes


def add_ssr_metrics(info, records, expected_episodes):
    """Preserve native metrics and append episode-weighted SSR percentages."""
    all_scores = []
    group_scores = {}
    seen = set()
    for task in info["per_task"]:
        key = (task["task_group"], task["task_id"])
        if key in seen:
            raise RuntimeError(f"Duplicate task metrics: {key}")
        seen.add(key)
        episodes = records[key]
        metrics = task["metrics"]
        successes = [bool(x) for x in metrics["successes"]]
        if len(episodes) != expected_episodes or len(successes) != expected_episodes:
            raise RuntimeError(f"SSR episode count mismatch for {key}: {len(episodes)}")
        if [ep["success"] for ep in episodes] != successes:
            raise RuntimeError(f"SSR and native SR disagree for {key}")
        scores = [ep["soft_success"] for ep in episodes]
        metrics["pc_soft_success"] = 100 * sum(scores) / len(scores)
        metrics["soft_success_episodes"] = episodes
        group_scores.setdefault(key[0], []).extend(scores)
        all_scores.extend(scores)
    if seen != set(records) or not all_scores:
        raise RuntimeError("Missing SSR task results")
    for group, scores in group_scores.items():
        aggregate = info["per_group"][group]
        if len(scores) != aggregate["n_episodes"]:
            raise RuntimeError(f"SSR group count mismatch: {group}")
        aggregate["pc_soft_success"] = 100 * sum(scores) / len(scores)
    overall = info["overall"]
    if len(all_scores) != overall["n_episodes"]:
        raise RuntimeError("SSR overall episode count mismatch")
    overall["pc_soft_success"] = 100 * sum(all_scores) / len(all_scores)
    if overall["pc_soft_success"] + 1e-9 < overall["pc_success"]:
        raise RuntimeError("SSR cannot be less than SR")
    info["ssr_definition"] = (
        "Mean fraction of BDDL goal predicates satisfied after the final policy action, multiplied by 100."
    )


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
        if not path.is_file() or path.name == "training_state.pt":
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
        sum(bool(x) for x in r["per_task"][0]["metrics"]["successes"]) for r in results
    )
    if not n:
        return {
            "n_episodes": 0,
            "n_success": 0,
            "pc_success": None,
            "pc_soft_success": None,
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
    p.add_argument("--device", default="auto", choices=["auto", "cuda"])
    p.add_argument("--task", default="libero_spatial")
    p.add_argument("--task-ids", default="all")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--start-seed", type=int, default=42)
    p.add_argument("--max-videos", type=int, default=2)
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--control-mode", choices=["relative", "absolute"], default="relative"
    )
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Override execution horizon; defaults to saved checkpoint config",
    )
    p.add_argument(
        "--soft-reset",
        action="store_true",
        help="Request soft reset if supported by installed LeRobot",
    )
    args = p.parse_args()
    if args.n_action_steps is not None and args.n_action_steps < 1:
        p.error("n-action-steps must be positive")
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
    import bitsandbytes as bnb
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all
    from peft import PeftModel

    cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig, got {type(cfg)}")
    if args.n_action_steps is not None:
        if args.n_action_steps > cfg.chunk_size:
            p.error("n-action-steps cannot exceed checkpoint chunk_size")
        cfg.n_action_steps = args.n_action_steps
    if (
        args.soft_reset
        and "hard_reset" not in inspect.signature(LiberoEnvConfig).parameters
    ):
        p.error("Installed LeRobot does not expose hard_reset")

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
    from importlib.metadata import version

    manifest = {
        "schema": 2,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "model_id": args.model_id,
        "tasks": [list(k) for k in task_keys],
        "episodes": args.episodes,
        "start_seed": args.start_seed,
        "max_videos": args.max_videos,
        "control_mode": args.control_mode,
        "quantization": "nf4_double",
        "device": "cuda",
        "n_action_steps": cfg.n_action_steps,
        "num_steps": cfg.num_steps,
        "soft_reset": args.soft_reset,
        "seed_protocol": "reset Python, NumPy and Torch RNG to start_seed per task",
        "versions": {
            name: version(name)
            for name in (
                "lerobot",
                "torch",
                "peft",
                "bitsandbytes",
                "transformers",
                "hf-libero",
            )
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
            metrics = task["metrics"]
            episodes = metrics["soft_success_episodes"]
            if (
                len(episodes) != args.episodes
                or len(metrics["successes"]) != args.episodes
            ):
                raise RuntimeError(f"Invalid saved SSR episode count: {path}")
            if [bool(e["success"]) for e in episodes] != [
                bool(x) for x in metrics["successes"]
            ]:
                raise RuntimeError(f"Invalid saved SR/SSR agreement: {path}")
            completed[(suite, tid)] = result
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    info = save_progress(out, manifest, completed)
    if info["complete"]:
        print("Evaluation already complete; no rollouts needed.")
        return

    device = "cuda"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("QLoRA evaluation requires CUDA with BF16 support")
    random.seed(args.start_seed)
    np.random.seed(args.start_seed)
    torch.manual_seed(args.start_seed)
    print(f"Checkpoint: {checkpoint}; device: {device}")
    print(
        f"Action execution steps: {cfg.n_action_steps}; denoising steps: {cfg.num_steps}"
    )

    # Training loaded the original base policy before replacing linear layers.
    # Build on CPU so bitsandbytes packs NF4 weights only on the CUDA transfer.
    cfg.device = "cpu"
    adapter = checkpoint / "lora_adapter"
    with (adapter / "adapter_config.json").open() as f:
        adapter_cfg = json.load(f)
    if adapter_cfg.get("peft_type") != "LORA":
        raise ValueError("Expected a standard PEFT LoRA adapter")
    print(f"Adapter rank: {adapter_cfg['r']}; alpha: {adapter_cfg['lora_alpha']}")
    policy = SmolVLAPolicy.from_pretrained(args.model_id, config=cfg, strict=True)
    policy.cpu()
    count = replace_linear_with_4bit(policy, TRAINABLE_HEAD_PREFIXES)
    if not count:
        raise RuntimeError("No backbone linear layers quantized")
    policy.requires_grad_(False)
    policy.model.vlm_with_expert = PeftModel.from_pretrained(
        policy.model.vlm_with_expert, str(adapter), is_trainable=False
    )
    restore_heads(policy, checkpoint, torch)
    policy.to(device).eval()
    policy.requires_grad_(False)
    cfg.device = device
    quant_layers = [m for m in policy.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if len(quant_layers) != count or any(
        m.weight.quant_state is None for m in quant_layers
    ):
        raise RuntimeError("NF4 quantization incomplete after CUDA transfer")
    print(f"NF4 quantized linear layers: {count}")
    # Load saved pipeline including local tokenizer artifact and normalization.
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    for suite, tid in task_keys:
        if STOP:
            break
        if (suite, tid) in completed:
            print(f"Skipping completed task: {suite}/{tid}", flush=True)
            continue
        # Task-local RNG makes a restarted task independent of earlier tasks.
        random.seed(args.start_seed)
        np.random.seed(args.start_seed)
        torch.manual_seed(args.start_seed)
        torch.cuda.manual_seed_all(args.start_seed)
        policy.reset()
        env_kwargs = dict(
            task=suite, task_ids=[tid], init_states=True, control_mode=args.control_mode
        )
        if args.soft_reset:
            env_kwargs["hard_reset"] = False
        env_cfg = LiberoEnvConfig(**env_kwargs)
        env_pre, env_post = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config
        )
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
        try:
            records = {
                (group, task_id): install_ssr_tracker(vec)
                for group, tasks in envs.items()
                for task_id, vec in tasks.items()
            }
            if set(records) != {(suite, tid)}:
                raise RuntimeError(f"Unexpected simulator tasks: {list(records)}")
            with (
                torch.no_grad(),
                torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            ):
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
            add_ssr_metrics(result, records, args.episodes)
            atomic_json(task_dir / f"{suite}_{tid}.json", result)
            completed[(suite, tid)] = result
            info = save_progress(out, manifest, completed)
        finally:
            for tasks in envs.values():
                for env in tasks.values():
                    env.close()
    if info["complete"]:
        print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
        print(f"Overall SSR: {info['overall']['pc_soft_success']:.2f}%")
        print(f"Results: {out / 'eval_info.json'}")
    else:
        print(
            "Interrupted: completed tasks saved. Resubmit the same command to resume.",
            flush=True,
        )
        raise SystemExit(75)


if __name__ == "__main__":
    main()
