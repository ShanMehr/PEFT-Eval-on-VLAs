"""Evaluate a standard LoRA SmolVLA checkpoint in LIBERO/MuJoCo."""
import argparse
import json
import os
import platform
import random
from pathlib import Path

if platform.system() != 'Darwin':
    os.environ.setdefault('MUJOCO_GL', 'egl')

BASE_MODEL = 'HuggingFaceVLA/smolvla_libero'
REQUIRED = ('config.json', 'policy_preprocessor.json', 'policy_postprocessor.json',
            'policy_preprocessor_step_5_normalizer_processor.safetensors',
            'policy_postprocessor_step_1_unnormalizer_processor.safetensors',
            'lora_adapter/adapter_config.json')


def validate_checkpoint(path):
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if not any((path / 'lora_adapter' / name).is_file() for name in
               ('adapter_model.safetensors', 'adapter_model.bin')):
        missing.append('lora_adapter/adapter_model.safetensors or .bin')
    if missing:
        raise FileNotFoundError(f'Incomplete checkpoint {path}: {missing}')
    return path


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / 'config.json').exists() or path.name.startswith('step_'):
        return validate_checkpoint(path)
    steps = sorted((p for p in path.iterdir() if p.is_dir() and
                    p.name.startswith('step_') and p.name[5:].isdigit()),
                   key=lambda p: int(p.name[5:]))
    if not steps:
        raise FileNotFoundError(f'No step_* checkpoints in {path}')
    return validate_checkpoint(steps[-1])


def restore_extra(policy, state, torch):
    if not isinstance(state, dict) or not state:
        raise ValueError('Expected a nonempty model state dictionary')
    current = policy.state_dict()
    bad = [k for k, v in state.items() if k not in current or
           not torch.is_tensor(v) or v.shape != current[k].shape]
    if bad:
        raise ValueError(f'Incompatible model weights: {bad[:20]}')
    policy.load_state_dict(state, strict=False)
    print(f'Restored {len(state)} additional model tensors')


def inspect_training_state(policy, checkpoint, torch, adapter_only):
    path = checkpoint / 'training_state.pt'
    if not path.exists():
        if not adapter_only:
            raise FileNotFoundError('No training_state.pt; use --adapter-only only if all other weights were frozen')
        return
    # Only load a trusted local training checkpoint. RNG state can require pickle.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(state, dict):
        raise ValueError('Unexpected training_state.pt format')
    print('Training state keys:', sorted(map(str, state)))
    candidates = ('model_state_dict', 'model', 'state_dict', 'trainable_weights',
                  'trainable_state_dict', 'non_lora_state_dict', 'other_trainable_weights',
                  'non_lora_trainable', 'non_lora_weights', 'non_lora_trainable_state_dict',
                  'policy_state_dict', 'policy')
    found = [k for k in candidates if k in state]
    if len(found) > 1:
        raise ValueError(f'Ambiguous model states in training_state.pt: {found}')
    if found:
        restore_extra(policy, state[found[0]], torch)
    elif not adapter_only:
        raise RuntimeError('No recognized model weights in training_state.pt. '
                           'Inspect the printed keys. If training froze every non-adapter '
                           'parameter, rerun with --adapter-only. Otherwise recover those weights.')
    else:
        print('Explicit adapter-only evaluation; assuming all other weights were frozen.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--model-id', default=BASE_MODEL)
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--task', default='libero_spatial')
    p.add_argument('--task-ids', default='all')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--start-seed', type=int, default=42)
    p.add_argument('--max-videos', type=int, default=2)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--control-mode', choices=['relative', 'absolute'], default='relative')
    p.add_argument('--soft-reset', action='store_true')
    p.add_argument('--adapter-only', action='store_true', help='Confirm that all non-adapter weights were frozen if no model tensors are saved in training_state.pt')
    args = p.parse_args()
    if args.episodes < 1 or args.max_videos < 0 or args.start_seed < 0:
        p.error('episodes must be positive; max-videos and start-seed must be nonnegative')
    try:
        ids = None if args.task_ids == 'all' else [int(x) for x in args.task_ids.split(',')]
        if ids is not None and (not ids or len(set(ids)) != len(ids) or any(x < 0 or x > 9 for x in ids)):
            raise ValueError
    except ValueError:
        p.error('task-ids must be all or unique comma-separated IDs 0 through 9')
    checkpoint = resolve_checkpoint(args.checkpoint)
    import numpy as np
    import torch
    from peft import PeftModel
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    random.seed(args.start_seed)
    np.random.seed(args.start_seed)
    torch.manual_seed(args.start_seed)
    print(f'Checkpoint: {checkpoint}; device: {device}')
    cfg = SmolVLAConfig.from_pretrained(str(checkpoint))
    cfg.device = device
    adapter = checkpoint / 'lora_adapter'
    with (adapter / 'adapter_config.json').open() as f:
        adapter_cfg = json.load(f)
    if adapter_cfg.get('peft_type') != 'LORA':
        raise ValueError('This evaluator expects a standard PEFT LoRA adapter')
    policy = SmolVLAPolicy.from_pretrained(args.model_id, config=cfg, strict=True)
    policy.model.vlm_with_expert = PeftModel.from_pretrained(
        policy.model.vlm_with_expert, str(adapter), is_trainable=False)
    inspect_training_state(policy, checkpoint, torch, args.adapter_only)
    policy.to(device).eval()
    policy.requires_grad_(False)
    # Preserve checkpoint transforms and normalization; change only inference device.
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': device}})
    env_cfg = LiberoEnv(task=args.task, task_ids=ids, init_states=True,
                        hard_reset=not args.soft_reset, control_mode=args.control_mode)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    out = args.output_dir or Path('eval_logs') / checkpoint.parent.name / checkpoint.name / args.task
    out.mkdir(parents=True, exist_ok=True)
    videos = out / 'videos'
    videos.mkdir(exist_ok=True)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    try:
        with torch.no_grad():
            info = eval_policy_all(envs=envs, policy=policy, env_preprocessor=env_pre,
                                   env_postprocessor=env_post, preprocessor=pre, postprocessor=post,
                                   n_episodes=args.episodes, max_episodes_rendered=args.max_videos,
                                   videos_dir=videos, start_seed=args.start_seed)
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
    print(f'Results: {out / "eval_info.json"}')


if __name__ == '__main__':
    main()
