import datetime
import importlib.util
import json
import math
import os
import shutil
import signal
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from tqdm import tqdm

lora_sp_root = Path("/home/jet/UCDavis/ECS_271/LoRA-SP")
if str(lora_sp_root) not in sys.path:
    sys.path.insert(0, str(lora_sp_root))

if "common" not in sys.modules:
    common_pkg = types.ModuleType("common")
    common_pkg.__path__ = [str(lora_sp_root / "common")]
    sys.modules["common"] = common_pkg

if "common.policies" not in sys.modules:
    policies_pkg = types.ModuleType("common.policies")
    policies_pkg.__path__ = [str(lora_sp_root / "common" / "policies")]
    sys.modules["common.policies"] = policies_pkg

lora_msp_path = lora_sp_root / "common" / "policies" / "lora_msp.py"
spec = importlib.util.spec_from_file_location("common.policies.lora_msp", lora_msp_path)
lora_msp_mod = importlib.util.module_from_spec(spec)
sys.modules["common.policies.lora_msp"] = lora_msp_mod
spec.loader.exec_module(lora_msp_mod)

LoraMSPConfig = lora_msp_mod.LoraMSPConfig
LoraMSPLinear = lora_msp_mod.LoraMSPLinear

RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
# OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_libero_train")
# STATS_DIR = Path("./outputs/training")
OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_libero_train_rank_32")
STATS_DIR = Path("./outputs/training_rank_32")

# Parameters for Training
BATCH_SIZE = 4 
GRAD_ACCUM_STEPS = 8
MAX_STEPS =5000  # to a higher value like 5000 or 10000
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500  # number of warmup steps for learning rate
SPLIT_SEED = 43  # set to random number
SAVE_EVERY_STEPS = 1000  # 2500 takes too long, about 20 minutes
LOG_EVERY_STEPS = 10
VALIDATION_LOSS_INTERVAL = 1000  # how often to run validation
ACTION_METRIC_LOSS_INTERVAL = 250  # how often to log action chunk loss vs ground truth
MAX_NUM_WORKERS = 2
ACTION_CHUNK_SIZE = 50  # fallback chunk size if policy config has none
ACTION_STEPS = 10
MAX_TEST_BATCHES: int | None = 100
MAX_VAL_BATCHES: int | None = 500

DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
EPISODES = [0, 1, 2, 3] if DRY_RUN else None

# if DRY_RUN:
#     OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_dry_run")
#     BATCH_SIZE = 4
#     GRAD_ACCUM_STEPS = 2
#     MAX_STEPS = 20
#     WARMUP_STEPS = 5
#     SAVE_EVERY_STEPS = 20
#     LOG_EVERY_STEPS = 5
#     VALIDATION_LOSS_INTERVAL = 10
#     ACTION_METRIC_LOSS_INTERVAL = 10
#     MAX_TEST_BATCHES = 5
#     MAX_VAL_BATCHES = 20
# if DRY_RUN:
#     OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_30m_run")
#     BATCH_SIZE = 4
#     GRAD_ACCUM_STEPS = 8
#     MAX_STEPS = 600  # Adjust up/down after checking time per 50 steps
#     WARMUP_STEPS = 50
#     SAVE_EVERY_STEPS = 200
#     LOG_EVERY_STEPS = 25
#     VALIDATION_LOSS_INTERVAL = 300
#     ACTION_METRIC_LOSS_INTERVAL = 100
#     MAX_TEST_BATCHES = 25
#     MAX_VAL_BATCHES = 100

if DRY_RUN:
    # OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_dry_run_rank_32")
    OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_libero_train_rank_32")
    BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 8
    MAX_STEPS = 20
    WARMUP_STEPS = 5
    SAVE_EVERY_STEPS = 20
    LOG_EVERY_STEPS = 5
    VALIDATION_LOSS_INTERVAL = 10
    ACTION_METRIC_LOSS_INTERVAL = 10
    MAX_TEST_BATCHES = 5
    MAX_VAL_BATCHES = 20

# LORA_SP_R = 16
# LORA_SP_ALPHA = 32
# LORA_SP_NUM_EXPERTS = 16
# LORA_SP_TARGET_THRESHOLD = 0.9

LORA_SP_R = 32
LORA_SP_ALPHA = 64
LORA_SP_NUM_EXPERTS = 32
LORA_SP_TARGET_THRESHOLD = 0.9
LORA_SP_TARGET_THRESHOLD_INIT = 0.9
USE_SPEC_LOSS = True


TARGET_PREFIXES = ()
TARGET_KEYWORDS = (
    ".q_proj",
    ".k_proj",
    ".v_proj",
    ".o_proj",
    ".gate_proj",
    ".up_proj",
    ".down_proj",
    ".out_proj",
)

TRAINABLE_HEAD_PREFIXES = (
    "model.state_proj",
    "model.action_in_proj",
    "model.action_out_proj",
    "model.action_time_mlp_in",
    "model.action_time_mlp_out",
)

_STOP_REQUESTED = False


def is_main_process(rank: int) -> bool:
    return rank == 0


def rank_print(msg: str, rank: int = 0):
    if rank == 0:
        print(msg, flush=True)


def ddp_barrier(is_distributed: bool):
    if is_distributed and dist.is_initialized():
        dist.barrier()


def _handle_signal(signum, frame):
    """Handle SIGTERM & SIGINT & SIGUSR1 for HPC time-limit checkpoints."""
    global _STOP_REQUESTED
    print(
        f"\nReceived signal {signum}. Saving checkpoint after current step...",
        flush=True,
    )
    _STOP_REQUESTED = True


def register_signal_handlers():
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _handle_signal)


def sync_stop_flag(device: torch.device, is_distributed: bool) -> bool:
    """All ranks agree on whether to stop (prevents rank divergence / NCCL hangs)."""
    flag = torch.tensor(1 if _STOP_REQUESTED else 0, device=device, dtype=torch.int32)
    if is_distributed:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=60),
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return device, local_rank, rank, world_size, True

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device, 0, 0, 1, False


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
                parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)


def build_delta_timestamps(policy_cfg, fps: float):
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        chunk_size = getattr(policy_cfg, "n_action_steps", ACTION_CHUNK_SIZE)
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


def _normalize_batch(raw_batch: dict, preprocessor, device: torch.device) -> dict:
    """Preprocess, rename LIBERO camera keys to what SmolVLA expects, move to device."""
    batch = preprocessor(raw_batch)
    for src_key, dst_key in RENAME_MAP.items():
        if src_key in batch and dst_key not in batch:
            batch[dst_key] = batch[src_key]
    for k, v in batch.items():
        if torch.is_tensor(v) and v.device != device:
            batch[k] = v.to(device)
    return batch


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """Find the highest-step LoRA-SP checkpoint directory."""
    if not output_dir.exists():
        return None

    candidates = []
    for path in output_dir.iterdir():
        if not path.is_dir() or not path.name.startswith("step_"):
            continue
        if not (path / "trainable_state.pt").exists():
            continue
        try:
            step = int(path.name.split("_", 1)[1])
            candidates.append((step, path))
        except ValueError:
            continue

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def save_lora_sp_checkpoint(
    raw_policy: SmolVLAPolicy,
    preprocess,
    postprocess,
    save_dir: Path,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    opt_step: int = 0,
    rank: int = 0,
    is_distributed: bool = False,
):
    if is_main_process(rank):
        tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        trainable_names = {
            name for name, param in raw_policy.named_parameters() if param.requires_grad
        }
        trainable_state = {
            k: v.detach().cpu()
            for k, v in raw_policy.state_dict().items()
            if k in trainable_names
        }
        torch.save(trainable_state, tmp_dir / "trainable_state.pt")

        raw_policy.config.save_pretrained(tmp_dir)
        preprocess.save_pretrained(tmp_dir)
        postprocess.save_pretrained(tmp_dir)

        if optimizer is not None and scheduler is not None:
            training_state = {
                "opt_step": opt_step,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cpu_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                ),
            }
            torch.save(training_state, tmp_dir / "training_state.pt")

        if save_dir.exists():
            shutil.rmtree(save_dir)
        tmp_dir.rename(save_dir)
        print(f"Saved LoRA-SP checkpoint to {save_dir} (step {opt_step})", flush=True)

    ddp_barrier(is_distributed)


def optimize_cuda_configuration(device: torch.device, rank: int = 0):
    if device.type != "cuda":
        rank_print(f"Running on {device.type} (no CUDA optimizations applied)", rank)
        return

    device_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    bf16_supported = torch.cuda.is_bf16_supported()
    rank_print(
        f"GPU[{rank}]: {device_name} | Capability: {capability} | BF16: {bf16_supported}",
        rank,
    )
    rank_print(
        f"Flash Attention: {torch.backends.cuda.flash_sdp_enabled()} | "
        f"Memory Efficient: {torch.backends.cuda.mem_efficient_sdp_enabled()} | "
        f"Math: {torch.backends.cuda.math_sdp_enabled()}",
        rank,
    )


@dataclass
class Evaluation_Statistics:
    avg_loss: float = 0
    total_steps: int = MAX_STEPS
    action_metric_count: int = 0

    action_mse_losses: list[float] = field(default_factory=list)
    action_mae_losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)
    flow_matching_losses: list[float] = field(default_factory=list)
    scaled_losses: list[float] = field(default_factory=list)
    avg_val_losses: list[float] = field(default_factory=list)
    task_losses: list[float] = field(default_factory=list)
    spec_losses: list[float] = field(default_factory=list)
    bal_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)

    peak_vram_gb: float = 0


def compute_action_metrics(raw_policy, batch, device):
    """Compare ground-truth actions with predicted actions in inference mode."""
    was_training = raw_policy.training
    try:
        raw_policy.eval()
        raw_policy.reset()

        with torch.inference_mode():
            amp_context = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else nullcontext()
            )

            with amp_context:
                predicted_actions = raw_policy.predict_action_chunk(batch)

            target_actions = batch["action"]

            T = min(predicted_actions.shape[1], target_actions.shape[1])
            A = min(predicted_actions.shape[2], target_actions.shape[2])

            predicted_actions = predicted_actions[:, :T, :A].float()
            target_actions = target_actions[:, :T, :A].float()

            squared_error = (predicted_actions - target_actions).square()
            absolute_error = (predicted_actions - target_actions).abs()

            action_is_pad = batch.get("action_is_pad")
            if action_is_pad is not None:
                mask = (~action_is_pad[:, :T]).unsqueeze(-1).expand_as(squared_error)
                denominator = mask.sum().clamp_min(1)
                mse = (squared_error * mask).sum() / denominator
                mae = (absolute_error * mask).sum() / denominator
            else:
                mse = squared_error.mean()
                mae = absolute_error.mean()

        return mse.item(), mae.item()
    finally:
        raw_policy.train(was_training)

def validate_smolvla(
    raw_policy,
    validation_dataloader,
    validation_dataset_preprocessor,
    device: torch.device,
    max_batches: int | None = MAX_VAL_BATCHES,
    rank: int = 0,
) -> float:
    print("Validating Model", flush=True)
    was_training = raw_policy.training
    raw_policy.eval()

    total_loss = 0.0
    total_samples = 0
    total_batches = (
        min(len(validation_dataloader), max_batches)
        if max_batches is not None
        else len(validation_dataloader)
    )

    amp_context = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    val_pbar = tqdm(
        total=total_batches,
        desc="Validation",
        unit="batch",
        disable=not is_main_process(rank),
        leave=False,
        dynamic_ncols=True,
    )

    try:
        with torch.inference_mode():
            for batch_idx, raw_batch in enumerate(validation_dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                batch = _normalize_batch(raw_batch, validation_dataset_preprocessor, device)

                with amp_context:
                    outputs = raw_policy(batch)
                    loss = outputs[0] if isinstance(outputs, tuple) else outputs
                    batch_size = batch["action"].shape[0]
                    total_loss += loss.detach().float().item() * batch_size
                    total_samples += batch_size
                val_pbar.set_postfix(val_loss=f"{total_loss / max(1, total_samples):.4f}")
                val_pbar.update(1)
    finally:
        val_pbar.close()

    raw_policy.train(was_training)
    return total_loss / max(1, total_samples)


def test_smolvla(raw_policy: SmolVLAPolicy, episodes, num_workers, device: torch.device, rank: int = 0):
    test_meta_dataset = LeRobotDataset(DATASET_ID, episodes=episodes)
    test_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=episodes,
        delta_timestamps=build_delta_timestamps(
            raw_policy.config,
            test_meta_dataset.meta.fps,
        ),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    test_preprocessor, _postprocess = make_pre_post_processors(
        raw_policy.config,
        MODEL_ID,
        dataset_stats=test_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    total_batches = (
        min(len(test_dataloader), MAX_TEST_BATCHES)
        if MAX_TEST_BATCHES is not None
        else len(test_dataloader)
    )

    test_stats = Evaluation_Statistics(total_steps=0)
    total_loss = 0.0
    total_samples = 0
    total_mse = 0.0
    total_mae = 0.0

    raw_policy.eval()
    raw_policy.reset()

    target_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    test_pbar = tqdm(
        total=total_batches,
        desc="Test Eval",
        unit="batch",
        disable=not is_main_process(rank),
        leave=False,
        dynamic_ncols=True,
    )

    try:
        with torch.inference_mode():
            for batch_index, raw_batch in enumerate(test_dataloader):
                batch = _normalize_batch(raw_batch, test_preprocessor, device)

                amp_context = (
                    torch.amp.autocast(device_type=device.type, dtype=target_dtype)
                    if device.type == "cuda"
                    else nullcontext()
                )

                with amp_context:
                    outputs = raw_policy(batch)
                    loss = outputs[0] if isinstance(outputs, tuple) else outputs

                action_mse, action_mae = compute_action_metrics(raw_policy, batch, device)

                loss_value = loss.detach().float().item()
                batch_size = batch["action"].shape[0]

                total_loss += loss_value * batch_size
                total_samples += batch_size
                test_stats.flow_matching_losses.append(loss_value)

                total_mse += action_mse * batch_size
                total_mae += action_mae * batch_size

                test_stats.action_mse_losses.append(action_mse)
                test_stats.action_mae_losses.append(action_mae)
                test_stats.action_metric_count += 1

                test_pbar.set_postfix(
                    loss=f"{total_loss / max(1, total_samples):.4f}",
                    mae=f"{total_mae / max(1, total_samples):.4f}",
                )
                test_pbar.update(1)

                print(
                    f"Test Batch {batch_index + 1}/{len(test_dataloader)} | "
                    f"Loss: {loss_value:.6f} | "
                    f"MSE: {action_mse:.6f} | "
                    f"MAE: {action_mae:.6f}",
                    flush=True,
                )
                if MAX_TEST_BATCHES is not None and (batch_index + 1) >= MAX_TEST_BATCHES:
                    break
    finally:
        test_pbar.close()

    test_stats.avg_loss = total_loss / max(1, total_samples)
    if device.type == "cuda":
        test_stats.peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    return test_stats


def dump_stats(
    train_stats: Evaluation_Statistics | None,
    test_stats: Evaluation_Statistics | None,
    rank: int = 0,
):
    if not is_main_process(rank):
        return
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    if train_stats is not None:
        with open(STATS_DIR / "lora_sp_rank_32_train_evaluation_statistics.json", "w") as f:
            json.dump(vars(train_stats), f, indent=4)
    if test_stats is not None:
        with open(STATS_DIR / "lora_sp_rank_32_test_evaluation_statistics.json", "w") as f:
            json.dump(vars(test_stats), f, indent=4)


def construct_smolvla_policy_lora_sp(rank: int = 0) -> SmolVLAPolicy:
    rank_print(f"Loading base policy: {MODEL_ID}", rank)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
    policy.config.n_action_steps = ACTION_STEPS

    for param in policy.parameters():
        param.requires_grad = False

    msp_cfg = LoraMSPConfig(
        r=LORA_SP_R,
        alpha=LORA_SP_ALPHA,
        num_experts=LORA_SP_NUM_EXPERTS,
        target_threshold=LORA_SP_TARGET_THRESHOLD,
        target_threshold_init=LORA_SP_TARGET_THRESHOLD_INIT,
        use_spec_loss=USE_SPEC_LOSS,
    )
    apply_lora_sp(policy, TARGET_PREFIXES, TARGET_KEYWORDS, msp_cfg)

    # Heads stay trainable in their original dtype (no bf16 cast): mixed-dtype
    # trainable params were a DDP/optimizer hazard and the working script doesn't do it.
    for name, param in policy.named_parameters():
        if any(name.startswith(p) for p in TRAINABLE_HEAD_PREFIXES):
            param.requires_grad = True

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        trainable_state = torch.load(
            resume_dir / "trainable_state.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(trainable_state, strict=False)
        rank_print(f"Loaded LoRA-SP weights from {resume_dir}", rank)

    return policy


def train_smolvla(
    policy: nn.Module,
    raw_policy: SmolVLAPolicy,
    train_episodes: list,
    val_episodes: list,
    num_workers: int,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    is_distributed: bool = False,
) -> Evaluation_Statistics:
    training_stats = Evaluation_Statistics(total_steps=MAX_STEPS)

    opt_step = 0
    register_signal_handlers()
    raw_policy.config.n_action_steps = ACTION_STEPS

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        rank_print(f"Found checkpoint to recover: {resume_dir}", rank)

    train_metadata = LeRobotDataset(DATASET_ID, episodes=train_episodes)
    train_delta_timestamps = build_delta_timestamps(
        raw_policy.config, train_metadata.meta.fps
    )
    train_dataset = LeRobotDataset(
        DATASET_ID, episodes=train_episodes, delta_timestamps=train_delta_timestamps
    )

    train_preprocess, _train_postprocess = make_pre_post_processors(
        raw_policy.config,
        MODEL_ID,
        dataset_stats=train_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    trainable_params = [p for p in raw_policy.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    rank_print(f"Trainable parameters: {trainable_count:,}", rank)

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-4)

    def lr_lambda(step: int):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if resume_dir is not None:
        state_file = resume_dir / "training_state.pt"
        if state_file.exists():
            train_state = torch.load(state_file, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(train_state["optimizer"])
            scheduler.load_state_dict(train_state["scheduler"])
            opt_step = train_state["opt_step"]
            torch.set_rng_state(train_state["cpu_rng_state"])
            if train_state.get("cuda_rng_state") is not None and device.type == "cuda":
                torch.cuda.set_rng_state(train_state["cuda_rng_state"])
            rank_print(f"Restored full state at step {opt_step}.", rank)
        else:
            opt_step = int(resume_dir.name.split("_", 1)[1])
            scheduler.last_epoch = opt_step
            for param_group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                param_group["lr"] = lr
            rank_print(
                f"Recovered checkpoint at step {opt_step} "
                f"(LR={optimizer.param_groups[0]['lr']:.2e}, fresh optimizer state).",
                rank,
            )

    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=SPLIT_SEED,
            drop_last=True,
        )
        if is_distributed
        else None
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    if is_main_process(rank):
        validation_metadata = LeRobotDataset(DATASET_ID, episodes=val_episodes)
        validation_delta_time_steps = build_delta_timestamps(
            raw_policy.config, validation_metadata.meta.fps
        )
        validation_dataset = LeRobotDataset(
            DATASET_ID,
            episodes=val_episodes,
            delta_timestamps=validation_delta_time_steps,
        )

        validation_preprocess, _val_postprocess = make_pre_post_processors(
            raw_policy.config,
            MODEL_ID,
            dataset_stats=validation_dataset.meta.stats,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )

        validation_dataloader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
    else:
        validation_dataloader = None
        validation_preprocess = None

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    epoch = 0
    running_loss = 0.0
    accum_task_loss = 0.0
    accum_spec_loss = 0.0
    accum_bal_loss = 0.0
    accum_z_loss = 0.0
    stop_synced = False  # rank-consistent stop decision

    msp_modules = [m for m in raw_policy.modules() if isinstance(m, LoraMSPLinear)]

    amp_context = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    rank_print(
        f"Starting LoRA-SP DDP training (world_size={world_size}) from step {opt_step} to {MAX_STEPS}...",
        rank,
    )
    pbar = tqdm(
        total=MAX_STEPS,
        initial=opt_step,
        desc="LoRA-SP Train",
        unit="step",
        disable=not is_main_process(rank),
        dynamic_ncols=True,
    )
    try:
        while opt_step < MAX_STEPS and not stop_synced:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            epoch += 1

            for raw_batch in train_dataloader:
                if opt_step >= MAX_STEPS or stop_synced:
                    break

                batch = _normalize_batch(raw_batch, train_preprocess, device)

                is_accum_boundary = ((micro_step + 1) % GRAD_ACCUM_STEPS == 0)
                sync_ctx = (
                    policy.no_sync()
                    if (is_distributed and not is_accum_boundary)
                    else nullcontext()
                )

                # forward + backward both inside no_sync so gradients only all-reduce
                # on the accumulation boundary.
                with sync_ctx:
                    with amp_context:
                        outputs = policy(batch)  # goes through DDP.__call__
                        loss = outputs[0] if isinstance(outputs, tuple) else outputs

                        spec_losses = [m.compute_spec_loss() for m in msp_modules]
                        bal_losses = [
                            loss_t
                            for m in msp_modules
                            if (loss_t := m.compute_balance_loss()) is not None
                        ]
                        z_losses = [
                            loss_t
                            for m in msp_modules
                            if (loss_t := m.compute_z_loss()) is not None
                        ]

                        spec_loss = (
                            torch.stack(spec_losses).mean()
                            if spec_losses
                            else torch.tensor(0.0, device=device)
                        )
                        bal_loss = (
                            torch.stack(bal_losses).mean()
                            if bal_losses
                            else torch.tensor(0.0, device=device)
                        )
                        z_loss = (
                            torch.stack(z_losses).mean()
                            if z_losses
                            else torch.tensor(0.0, device=device)
                        )

                        total_loss = (
                            loss + 1e-2 * spec_loss + 1e-3 * bal_loss + 1e-2 * z_loss
                        )
                        # Zero-valued term touching every trainable param so DDP sees a
                        # gradient for all of them (required with find_unused_parameters=False).
                        graph_anchor = sum((p.sum() * 0.0) for p in trainable_params)
                        total_loss = total_loss + graph_anchor
                        scaled_loss = total_loss / GRAD_ACCUM_STEPS

                    scaled_loss.backward()

                loss_value = loss.detach().float().item()
                spec_val = spec_loss.detach().float().item()
                bal_val = bal_loss.detach().float().item()
                z_val = z_loss.detach().float().item()
                scaled_val = scaled_loss.detach().float().item()

                running_loss += loss_value
                accum_task_loss += loss_value / GRAD_ACCUM_STEPS
                accum_spec_loss += spec_val / GRAD_ACCUM_STEPS
                accum_bal_loss += bal_val / GRAD_ACCUM_STEPS
                accum_z_loss += z_val / GRAD_ACCUM_STEPS

                if is_main_process(rank):
                    training_stats.flow_matching_losses.append(loss_value)
                    training_stats.scaled_losses.append(scaled_val)

                micro_step += 1
                if is_accum_boundary:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable_params, max_norm=1.0
                    ).item()
                    current_lr = scheduler.get_last_lr()[0]

                    if is_main_process(rank):
                        training_stats.grad_norms.append(grad_norm)
                        training_stats.learning_rates.append(current_lr)
                        training_stats.task_losses.append(accum_task_loss)
                        training_stats.spec_losses.append(accum_spec_loss)
                        training_stats.bal_losses.append(accum_bal_loss)
                        training_stats.z_losses.append(accum_z_loss)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    opt_step += 1
                    if is_main_process(rank):
                        pbar.n = opt_step
                        pbar.set_postfix(
                            loss=f"{accum_task_loss:.4f}",
                            lr=f"{current_lr:.1e}",
                        )
                        pbar.refresh()

                    if opt_step % LOG_EVERY_STEPS == 0:
                        if device.type == "cuda":
                            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (
                                1024**3
                            )
                            torch.cuda.reset_peak_memory_stats(device)
                        else:
                            peak_vram_gb = 0.0

                        avg_loss = running_loss / (LOG_EVERY_STEPS * GRAD_ACCUM_STEPS)
                        training_stats.peak_vram_gb = peak_vram_gb
                        training_stats.avg_loss = avg_loss

                        rank_print(
                            f"Step {opt_step}/{MAX_STEPS} | "
                            f"Flow-Matching Loss: {avg_loss:.4f} | "
                            f"Running Loss: {running_loss:.4f} | "
                            f"spec={accum_spec_loss:.4f} bal={accum_bal_loss:.4f} z={accum_z_loss:.4f} | "
                            f"LR: {current_lr:.2e} | "
                            f"Grad Norm: {grad_norm:.4f} | "
                            f"Peak VRAM: {peak_vram_gb:.2f} GB",
                            rank,
                        )
                        running_loss = 0.0

                    if opt_step % ACTION_METRIC_LOSS_INTERVAL == 0:
                        if is_main_process(rank):
                            action_mse, action_mae = compute_action_metrics(
                                raw_policy, batch, device
                            )
                            training_stats.action_mae_losses.append(action_mae)
                            training_stats.action_mse_losses.append(action_mse)
                            training_stats.action_metric_count += 1
                            print(
                                f"Action MSE: {action_mse:.6f} | Action MAE: {action_mae:.6f}",
                                flush=True,
                            )
                        ddp_barrier(is_distributed)

                    if opt_step % VALIDATION_LOSS_INTERVAL == 0:
                        if is_main_process(rank):
                            val_average_loss = validate_smolvla(
                                raw_policy,
                                validation_dataloader,
                                validation_preprocess,
                                device,
                                max_batches=MAX_VAL_BATCHES,
                                rank=rank,
                            )
                            training_stats.avg_val_losses.append(val_average_loss)
                            print(
                                f"Validation Loss @ step {opt_step}: {val_average_loss:.6f}",
                                flush=True,
                            )
                        ddp_barrier(is_distributed)

                    accum_task_loss = 0.0
                    accum_spec_loss = 0.0
                    accum_bal_loss = 0.0
                    accum_z_loss = 0.0

                    # All ranks agree on stopping (collective, every optimizer step).
                    stop_synced = sync_stop_flag(device, is_distributed)

                    if opt_step % SAVE_EVERY_STEPS == 0 or stop_synced:
                        save_lora_sp_checkpoint(
                            raw_policy,
                            train_preprocess,
                            _train_postprocess,
                            OUTPUT_DIR / f"step_{opt_step}",
                            optimizer=optimizer,
                            scheduler=scheduler,
                            opt_step=opt_step,
                            rank=rank,
                            is_distributed=is_distributed,
                        )
                        if stop_synced:
                            rank_print(
                                "Cleanly exited after emergency checkpoint.", rank
                            )
                            training_stats.total_steps = opt_step
                            return training_stats
    finally:
        pbar.close()

    save_lora_sp_checkpoint(
        raw_policy,
        train_preprocess,
        _train_postprocess,
        OUTPUT_DIR / "checkpoint_final",
        optimizer=optimizer,
        scheduler=scheduler,
        opt_step=opt_step,
        rank=rank,
        is_distributed=is_distributed,
    )
    training_stats.total_steps = opt_step
    return training_stats


def main():
    device, local_rank, rank, world_size, is_distributed = setup_distributed()
    try:
        optimize_cuda_configuration(device, rank=rank)
        if is_main_process(rank):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            STATS_DIR.mkdir(parents=True, exist_ok=True)
        ddp_barrier(is_distributed)

        meta_ds = LeRobotDataset(DATASET_ID)
        if EPISODES is not None:
            selected_episodes = np.array(EPISODES)
        else:
            all_episodes = np.arange(meta_ds.meta.total_episodes)
            selected_episodes = np.random.default_rng(SPLIT_SEED).permutation(
                all_episodes
            )

        n_eps = len(selected_episodes)
        train_end = max(1, int(0.80 * n_eps))
        val_end = max(train_end + 1, int(0.90 * n_eps)) if n_eps >= 3 else train_end
        train_episodes = selected_episodes[:train_end].tolist()
        val_episodes = (
            selected_episodes[train_end:val_end].tolist() or train_episodes[:1]
        )
        test_episodes = selected_episodes[val_end:].tolist() or train_episodes[:1]

        cpu_count = os.cpu_count() or 1
        workers = max(1, min(cpu_count // (2 * world_size), MAX_NUM_WORKERS))
        rank_print(f"Workers allocated per rank: {workers}", rank)
        rank_print(
            f"Episodes: train={len(train_episodes)} val={len(val_episodes)} "
            f"test={len(test_episodes)}",
            rank,
        )

        raw_policy = construct_smolvla_policy_lora_sp(rank=rank).to(device)

        # DDP wrapped the same way as the working script.
        if is_distributed:
            policy = DDP(
                raw_policy,
                device_ids=[local_rank],
                find_unused_parameters=False,
            )
        else:
            policy = raw_policy

        train_stats = train_smolvla(
            policy=policy,
            raw_policy=raw_policy,
            train_episodes=train_episodes,
            val_episodes=val_episodes,
            num_workers=workers,
            device=device,
            rank=rank,
            world_size=world_size,
            is_distributed=is_distributed,
        )

        # Test on the trained model (skipped if training was stopped early by a signal)
        test_stats = None
        if train_stats.total_steps >= MAX_STEPS:
            if is_main_process(rank):
                test_stats = test_smolvla(
                    raw_policy, test_episodes, num_workers=workers, device=device
                )
            ddp_barrier(is_distributed)
        else:
            rank_print("Training stopped early; skipping test evaluation.", rank)

        dump_stats(train_stats, test_stats, rank=rank)
        ddp_barrier(is_distributed)
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()