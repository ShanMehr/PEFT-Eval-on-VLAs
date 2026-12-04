"""Evaluate a standard LoRA SmolVLA checkpoint in LIBERO/MuJoCo."""

import argparse
import json
import os
import platform
import random
from pathlib import Path

from lora.train_lora import MODEL_ID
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


class GoalProgress:
    """Record final-state goal satisfaction, before any simulator autoreset."""

    def __init__(self, env):
        self.env = env
        self.episodes = []
        self.last = None
        self.domain = None
        self.original = None
        self.had_override = False
        self.override = None
        self.reset_original = env.reset
        self.step_original = env.step
        env.reset = self.reset
        env.step = self.step

    def attach(self):
        # LeRobot LiberoEnv -> LIBERO OffScreenRenderEnv -> BDDL domain.
        domain = self.env.unwrapped._env.env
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
        result = self.reset_original(*args, **kwargs)
        self.attach()
        return result

    def step(self, action):
        self.attach()
        self.last = None
        result = self.step_original(action)
        if self.last is None:
            raise RuntimeError("SSR hook did not observe a simulator action")
        # One synchronous environment and one rollout per eval batch.
        # Keep the final action even when LeRobot stops at its own step limit.
        self.active = self.last.copy()
        self.active["success"] = bool(result[4]["is_success"])
        if self.active["success"] != all(self.active["satisfied"]):
            raise RuntimeError("LIBERO success disagrees with BDDL goal conjunction")
        return result

    def finish(self):
        if getattr(self, "active", None) is not None:
            self.episodes.append(self.active)
            self.active = None

    def close(self):
        self.detach()
        self.env.reset = self.reset_original
        self.env.step = self.step_original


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


def resolve_checkpoint(path: str | Path) -> Path:
    """
    Resolve a .pt checkpoint from a file path or run directory.
    NOTE: Unfortunately we got to different things cause we store different checkpointing data for each peft :(

    PhaseLora Checkpointing(Pattern):
      checkpoint_best.pt
      checkpoint_final.pt
      step_1.pt
      ...
      step_10000.pt

    Args:
        path: Path to a .pt file or a directory containing checkpoints.
        prefer: Which checkpoint to pick from a directory:
                "latest" (highest step_*.pt), "best" (checkpoint_best.pt),
                or "final" (checkpoint_final.pt).
    """
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix != ".pt":
            raise ValueError(f"Expected a .pt checkpoint file, got: {path}")
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path not found: {path}")

    # someone was irresponsible find the latest checkpoint
    steps = sorted(
        (
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix == ".pt"
            and p.stem.startswith("step_")
            and p.stem[5:].isdigit()
        ),
        key=lambda p: int(p.stem[5:]),
    )
    if steps:
        return steps[-1]

    # Fallback if no step_*.pt files exist
    # Try to find either a best or a final that the specifiy
    for fallback in ("checkpoint_final.pt", "checkpoint_best.pt"):
        candidate = path / fallback
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(f"No .pt checkpoints found in {path}")


def install_progress(envs):
    monitors = {}
    for suite, tasks in envs.items():
        for task_id, vec in tasks.items():
            if len(vec.envs) != 1:
                raise RuntimeError("SSR currently requires one synchronous environment")
            monitor = GoalProgress(vec.envs[0])
            # Vector resets mark rollout boundaries; internal LIBERO resets do not.
            original_reset = vec.reset

            def reset(*args, _original=original_reset, _monitor=monitor, **kwargs):
                _monitor.finish()
                return _original(*args, **kwargs)

            vec.reset = reset
            monitors[(suite, task_id)] = monitor
    return monitors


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

    # TODO: make checkpoint match new checkpoints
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

    # TODO: fix this, find a checkpoint with a config.json
    # cfg = SmolVLAConfig.from_pretrained(str(checkpoint))

    policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device)
    phase_lora_cfg = load_phase_lora_checkpoint(policy, checkpoint, device=device)
    cfg = policy.config

    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(args.model_id, config=cfg, strict=True)

    # Not to sure about this
    # policy.model.vlm_with_expert =

    policy.to(device).eval()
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
