"""Pretrained SmolVLA LIBERO baseline, with SR, SSR and task-level resume."""

import argparse
import fcntl
import json
import math
import os
import platform
import random
import tempfile
from pathlib import Path

if platform.system() == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

BASE_MODEL = "HuggingFaceVLA/smolvla_libero"
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"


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
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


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
    p.add_argument("--task", default=SUITES)
    p.add_argument("--task-ids", default="all")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-videos", type=int, default=12)
    p.add_argument("--start-seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    p.add_argument(
        "--output-dir", type=Path, default=Path("eval_logs/smolvla_baseline")
    )
    args = p.parse_args()
    suites = args.task.split(",")
    ids = (
        list(range(10))
        if args.task_ids == "all"
        else [int(x) for x in args.task_ids.split(",")]
    )
    if (
        not suites
        or len(set(suites)) != len(suites)
        or any(x not in SUITES.split(",") for x in suites)
        or not ids
        or len(set(ids)) != len(ids)
        or any(x not in range(10) for x in ids)
        or args.episodes < 1
        or args.max_videos < 0
        or args.start_seed < 0
    ):
        p.error("Invalid suites, task IDs, episodes, video limit or seed")

    from importlib.metadata import version

    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig

    try:
        from lerobot.envs.configs import LiberoEnvConfig as LiberoEnv
    except ImportError:
        from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all

    device = args.device
    if device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    keys = [(suite, tid) for suite in suites for tid in ids]
    out = args.output_dir.resolve()
    task_dir = out / "task_results"
    task_dir.mkdir(parents=True, exist_ok=True)
    videos = out / "videos"
    videos.mkdir(exist_ok=True)
    lock = (out / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(
        model_id=BASE_MODEL,
        tasks=[list(k) for k in keys],
        episodes=args.episodes,
        start_seed=args.start_seed,
        max_videos=args.max_videos,
        device=device,
        n_action_steps=10,
        control_mode="relative",
        quantization=None,
        lerobot=version("lerobot"),
        torch=version("torch"),
    )
    mp = out / "manifest.json"
    if mp.exists():
        if json.loads(mp.read_text()) != manifest:
            raise RuntimeError(
                "Evaluation settings changed; use a new output directory"
            )
    else:
        if any(task_dir.glob("*.json")):
            raise RuntimeError("Existing task results without manifest")
        atomic_json(mp, manifest)
    completed = {}
    for suite, tid in keys:
        path = task_dir / f"{suite}_{tid}.json"
        if path.exists():
            result = json.loads(path.read_text())
            task = result["per_task"][0]
            if (
                len(result["per_task"]) != 1
                or (task["task_group"], task["task_id"]) != (suite, tid)
                or result["overall"]["n_episodes"] != args.episodes
            ):
                raise RuntimeError(f"Invalid saved task: {path}")
            completed[suite, tid] = result
    info = save_progress(out, manifest, completed)
    if not info["complete"]:
        cfg = PreTrainedConfig.from_pretrained(BASE_MODEL)
        cfg.device = device
        cfg.use_amp = False
        cfg.n_action_steps = 10
        policy = SmolVLAPolicy.from_pretrained(BASE_MODEL, config=cfg).to(device).eval()
        policy.requires_grad_(False)
        pre, post = make_pre_post_processors(
            policy.config,
            pretrained_path=BASE_MODEL,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        for suite, tid in keys:
            if (suite, tid) in completed:
                continue
            random.seed(args.start_seed)
            np.random.seed(args.start_seed)
            torch.manual_seed(args.start_seed)
            policy.reset()
            env_cfg = LiberoEnv(
                task=suite, task_ids=[tid], init_states=True, control_mode="relative"
            )
            env_pre, env_post = make_env_pre_post_processors(
                env_cfg=env_cfg, policy_cfg=policy.config
            )
            envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
            try:
                records = {
                    (g, t): install_ssr_tracker(v)
                    for g, tasks in envs.items()
                    for t, v in tasks.items()
                }
                if set(records) != {(suite, tid)}:
                    raise RuntimeError("Unexpected simulator task")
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
                add_ssr_metrics(result, records, args.episodes)
                atomic_json(task_dir / f"{suite}_{tid}.json", result)
                completed[suite, tid] = result
                info = save_progress(out, manifest, completed)
            finally:
                for tasks in envs.values():
                    for env in tasks.values():
                        env.close()
    print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
    print(f"Overall SSR: {info['overall']['pc_soft_success']:.2f}%")
    print(f"Results: {out / 'eval_info.json'}")


if __name__ == "__main__":
    main()
