"""Evaluate LoRA-SP SmolVLA checkpoint in LIBERO/MuJoCo."""
import argparse
import importlib.util
import json
import os
import platform
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import eval_policy_all

if platform.system() != 'Darwin':
    os.environ.setdefault('MUJOCO_GL', 'egl')

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', required=True, type=Path)
p.add_argument('--model-id', default='HuggingFaceVLA/smolvla_libero')
p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
p.add_argument('--task', default='libero_spatial')
p.add_argument('--task-ids', default='all')
p.add_argument('--episodes', type=int, default=10)
p.add_argument('--start-seed', type=int, default=42)
p.add_argument('--max-videos', type=int, default=2)
p.add_argument('--output-dir', type=Path)
p.add_argument('--control-mode', choices=['relative', 'absolute'], default='relative')
p.add_argument('--soft-reset', action='store_true')

p.add_argument('--rank', type=int, default=16)
p.add_argument('--alpha', type=int, default=32)
p.add_argument('--num-experts', type=int, default=16)
p.add_argument('--target-threshold', type=float, default=0.9)

p.add_argument(
    '--adapter-only',
    action='store_true',
    help='Kept for CLI compatibility with LoRA-SP checkpoints',
)
args = p.parse_args()

BASE_MODEL = 'HuggingFaceVLA/smolvla_libero'
REQUIRED = (
    'config.json',
    'policy_preprocessor.json',
    'policy_postprocessor.json',
    'policy_preprocessor_step_5_normalizer_processor.safetensors',
    'policy_postprocessor_step_1_unnormalizer_processor.safetensors',
    'trainable_state.pt',
    'training_state.pt',
)

LORA_SP_R = args.rank
LORA_SP_ALPHA = args.alpha
LORA_SP_NUM_EXPERTS = args.num_experts
LORA_SP_TARGET_THRESHOLD = args.target_threshold

print("LORA_SP_R", LORA_SP_R)
print("LORA_SP_ALPHA", LORA_SP_ALPHA)
print("LORA_SP_NUM_EXPERTS", LORA_SP_NUM_EXPERTS)
print("LORA_SP_TARGET_THRESHOLD", LORA_SP_TARGET_THRESHOLD)

lora_sp_root = Path('/home/jet/UCDavis/ECS_271/LoRA-SP')
if str(lora_sp_root) not in sys.path:
    sys.path.insert(0, str(lora_sp_root))

if 'common' not in sys.modules:
    common_pkg = types.ModuleType('common')
    common_pkg.__path__ = [str(lora_sp_root / 'common')]
    sys.modules['common'] = common_pkg

if 'common.policies' not in sys.modules:
    policies_pkg = types.ModuleType('common.policies')
    policies_pkg.__path__ = [str(lora_sp_root / 'common' / 'policies')]
    sys.modules['common.policies'] = policies_pkg

lora_msp_path = lora_sp_root / 'common' / 'policies' / 'lora_msp.py'
_spec = importlib.util.spec_from_file_location('common.policies.lora_msp', lora_msp_path)
_lora_msp_mod = importlib.util.module_from_spec(_spec)
sys.modules['common.policies.lora_msp'] = _lora_msp_mod
_spec.loader.exec_module(_lora_msp_mod)

LoraMSPConfig = _lora_msp_mod.LoraMSPConfig
LoraMSPLinear = _lora_msp_mod.LoraMSPLinear

ACTION_STEPS = 10
TARGET_PREFIXES = ()
TARGET_KEYWORDS = (
    '.q_proj',
    '.k_proj',
    '.v_proj',
    '.o_proj',
    '.gate_proj',
    '.up_proj',
    '.down_proj',
    '.out_proj',
)
TRAINABLE_HEAD_PREFIXES = (
    'model.state_proj',
    'model.action_in_proj',
    'model.action_out_proj',
    'model.action_time_mlp_in',
    'model.action_time_mlp_out',
)


def validate_checkpoint(path):
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Incomplete LoRA-SP checkpoint {path}: {missing}')
    return path


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / 'config.json').exists() or path.name.startswith('step_'):
        return validate_checkpoint(path)
    steps = sorted(
        (
            p
            for p in path.iterdir()
            if p.is_dir() and p.name.startswith('step_') and p.name[5:].isdigit()
        ),
        key=lambda p: int(p.name[5:]),
    )
    if not steps:
        raise FileNotFoundError(f'No step_* checkpoints in {path}')
    return validate_checkpoint(steps[-1])


def _ensure_local_vec_envs(vec):
    if not hasattr(vec, '_envs'):
        return
    if not vec._envs and hasattr(vec, '_build_envs') and callable(vec._build_envs):
        vec._build_envs()
    if not vec._envs and getattr(vec, '_env_fns', None):
        vec._envs = [fn() for fn in vec._env_fns]


def goal_snapshot(raw_env):
    """Read BDDL goal predicates from the live LIBERO task domain."""
    domain = raw_env.env
    goals = domain.parsed_problem['goal_state']
    if not goals:
        raise RuntimeError('LIBERO task has no goal predicates; SSR undefined')
    predicates = [
        dict(predicate=list(goal), satisfied=bool(domain._eval_predicate(goal)))
        for goal in goals
    ]
    return {
        'predicates': predicates,
        'soft_success': sum(p['satisfied'] for p in predicates) / len(predicates),
    }


def install_ssr_tracker(vec):
    """Track final action state before LeRobot performs internal reset."""
    _ensure_local_vec_envs(vec)
    sub_envs = vec._envs if hasattr(vec, '_envs') else getattr(vec, 'envs', None)
    if vec.num_envs != 1 or not sub_envs or len(sub_envs) != 1:
        raise RuntimeError('SSR tracker requires a synchronous single-environment rollout')
    env = sub_envs[0].unwrapped
    original_step = env.step
    episodes = []
    steps = 0
    horizon = int(getattr(env, '_max_episode_steps', 0) or getattr(vec, 'max_episode_steps', 0) or 1000)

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
            raise RuntimeError('Could not capture LIBERO action state for SSR')
        _, _, terminated, truncated, info = result
        steps += 1
        if terminated or truncated or steps >= horizon:
            record = snapshots[0]
            record['episode_ix'] = len(episodes)
            record['steps'] = steps
            record['success'] = bool(info.get('is_success', False))
            if record['success'] != (record['soft_success'] == 1.0):
                raise RuntimeError('LIBERO success disagrees with goal predicates')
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
    for task in info['per_task']:
        key = (task['task_group'], task['task_id'])
        if key in seen:
            raise RuntimeError(f'Duplicate task metrics: {key}')
        seen.add(key)
        episodes = records[key]
        metrics = task['metrics']
        successes = [bool(x) for x in metrics['successes']]
        if len(episodes) != expected_episodes or len(successes) != expected_episodes:
            raise RuntimeError(f'SSR episode count mismatch for {key}: {len(episodes)}')
        if [ep['success'] for ep in episodes] != successes:
            raise RuntimeError(f'SSR and native SR disagree for {key}')
        scores = [ep['soft_success'] for ep in episodes]
        metrics['pc_soft_success'] = 100 * sum(scores) / len(scores)
        metrics['soft_success_episodes'] = episodes
        group_scores.setdefault(key[0], []).extend(scores)
        all_scores.extend(scores)
    if seen != set(records) or not all_scores:
        raise RuntimeError('Missing SSR task results')
    for group, scores in group_scores.items():
        aggregate = info['per_group'][group]
        if len(scores) != aggregate['n_episodes']:
            raise RuntimeError(f'SSR group count mismatch: {group}')
        aggregate['pc_soft_success'] = 100 * sum(scores) / len(scores)
    overall = info['overall']
    if len(all_scores) != overall['n_episodes']:
        raise RuntimeError('SSR overall episode count mismatch')
    overall['pc_soft_success'] = 100 * sum(all_scores) / len(all_scores)
    if overall['pc_soft_success'] + 1e-9 < overall['pc_success']:
        raise RuntimeError('SSR cannot be less than SR')
    info['ssr_definition'] = (
        'Mean fraction of BDDL goal predicates satisfied after the final policy action, multiplied by 100.'
    )


def apply_lora_sp(
    model: nn.Module,
    target_prefixes: tuple[str, ...],
    target_keywords: tuple[str, ...],
    msp_cfg: LoraMSPConfig,
):
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            in_scope = not target_prefixes or name.startswith(target_prefixes)
            matches_layer = any(name.endswith(kw) for kw in target_keywords)
            if in_scope and matches_layer:
                parent_name, attr_name = name.rsplit('.', 1) if '.' in name else ('', name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)


def construct_smolvla_policy_lora_sp(
    model_id: str,
    cfg,
    checkpoint_dir: Path,
    torch_mod,
) -> SmolVLAPolicy:
    print(f'Loading base policy: {model_id}', flush=True)
    policy = SmolVLAPolicy.from_pretrained(model_id, config=cfg)
    policy.config.n_action_steps = ACTION_STEPS

    for param in policy.parameters():
        param.requires_grad = False

    msp_cfg = LoraMSPConfig(
        r=LORA_SP_R,
        alpha=LORA_SP_ALPHA,
        num_experts=LORA_SP_NUM_EXPERTS,
        target_threshold=LORA_SP_TARGET_THRESHOLD,
        target_threshold_init=LORA_SP_TARGET_THRESHOLD,
        use_spec_loss=True,
    )
    apply_lora_sp(policy, TARGET_PREFIXES, TARGET_KEYWORDS, msp_cfg)

    for name, param in policy.named_parameters():
        if any(name.startswith(p) for p in TRAINABLE_HEAD_PREFIXES):
            param.requires_grad = True

    trainable_path = checkpoint_dir / 'trainable_state.pt'
    trainable_state = torch_mod.load(trainable_path, map_location='cpu', weights_only=True)
    missing_keys, unexpected_keys = policy.load_state_dict(trainable_state, strict=False)
    print(
        f'Loaded {len(trainable_state)} LoRA-SP tensors from {trainable_path} '
        f'(unexpected={len(unexpected_keys)}, missing_non_trainable={len(missing_keys)})',
        flush=True,
    )
    return policy


def main():
    
    if args.episodes < 1 or args.max_videos < 0 or args.start_seed < 0:
        p.error('episodes must be positive; max-videos and start-seed must be nonnegative')
    try:
        ids = None if args.task_ids == 'all' else [int(x) for x in args.task_ids.split(',')]
        if ids is not None and (
            not ids or len(set(ids)) != len(ids) or any(x < 0 or x > 9 for x in ids)
        ):
            raise ValueError
    except ValueError:
        p.error('task-ids must be all or unique comma-separated IDs 0 through 9')

    checkpoint = resolve_checkpoint(args.checkpoint)

    device = args.device
    if device == 'auto':
        device = (
            'cuda'
            if torch.cuda.is_available()
            else 'mps' if torch.backends.mps.is_available() else 'cpu'
        )
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')

    random.seed(args.start_seed)
    np.random.seed(args.start_seed)
    torch.manual_seed(args.start_seed)
    print(f'Checkpoint: {checkpoint}; device: {device}')

    cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError(f'Expected SmolVLAConfig, got {type(cfg)}')
    cfg.device = str(device)

    policy = construct_smolvla_policy_lora_sp(
        model_id=args.model_id,
        cfg=cfg,
        checkpoint_dir=checkpoint,
        torch_mod=torch,
    )
    policy.to(device).eval()
    policy.requires_grad_(False)

    # Preserve checkpoint transforms and normalization; change only inference device.
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': device}},
    )
    env_cfg = LiberoEnvConfig(
        task=args.task,
        task_ids=ids,
        init_states=True,
        hard_reset=not args.soft_reset,
        control_mode=args.control_mode,
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    out = args.output_dir or Path('eval_logs') / checkpoint.parent.name / checkpoint.name / args.task
    out.mkdir(parents=True, exist_ok=True)
    videos = out / 'videos'
    videos.mkdir(exist_ok=True)

    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    try:
        records = {
            (suite, task_id): install_ssr_tracker(vec)
            for suite, tasks in envs.items()
            for task_id, vec in tasks.items()
        }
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
        add_ssr_metrics(info, records, args.episodes)
    finally:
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
        raise TypeError(f'Cannot serialize {type(obj)}')

    info['evaluation_config'] = {**vars(args), 'checkpoint': str(checkpoint), 'device': device}
    with (out / 'eval_info.json').open('w') as f:
        json.dump(info, f, indent=2, default=encode)
    print(json.dumps(info['overall'], indent=2, default=encode))
    print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
    print(f"Overall SSR: {info['overall']['pc_soft_success']:.2f}%")
    print(f'Results: {out / "eval_info.json"}')


if __name__ == '__main__':
    main()