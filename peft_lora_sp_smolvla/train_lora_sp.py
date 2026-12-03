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
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from torch import nn
from torch.utils.data import DataLoader


lora_sp_root = Path("lora-sp")
# lora_sp_root = Path("lora-sp")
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

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_libero_train")
STATS_DIR = Path("./outputs/training")

BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 20000
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500
SPLIT_SEED = 43
SAVE_EVERY_STEPS = 1000
LOG_EVERY_STEPS = 50
ACTION_STEPS = 10
MAX_TEST_BATCHES = 10

DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
EPISODES = [0, 1, 2, 3] if DRY_RUN else None

if DRY_RUN:
    OUTPUT_DIR = Path("./outputs/smolvla_lora_sp_dry_run")
    BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 2
    MAX_STEPS = 20
    WARMUP_STEPS = 5
    SAVE_EVERY_STEPS = 20
    LOG_EVERY_STEPS = 5
    MAX_TEST_BATCHES = 5

LORA_SP_R = 16
LORA_SP_ALPHA = 32
LORA_SP_NUM_EXPERTS = 16
LORA_SP_TARGET_THRESHOLD = 0.9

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


def _handle_signal(signum, frame):
    """
    Handle SIGTERM & SIGWARN
    UCD Hive HPC sends SIGTERM before SIGKILL when we are about to run out of time
    """
    global _STOP_REQUESTED
    print(
        f"\nReceived signal {signum}. Saving checkpoint after current step...",
        flush=True,
    )
    _STOP_REQUESTED = True


def register_signal_handlers():
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _handle_signal)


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
                parent_name, attr_name = (
                    name.rsplit(".", 1) if "." in name else ("", name)
                )
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)


def build_delta_timestamps(policy_cfg, fps: float):
    # Calculate delta timestamps for action chunking
    # based on policy config and dataset fps

    # Detetermine chunk size from policy config
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        # if the action chunk is not initialized, use the default n_action_steps
        # otherwise we choose the action chunk to be 50, as per the default in SmolVLA paper
        default_action_chunk_size = ACTION_CHUNK_SIZE
        chunk_size = getattr(policy_cfg, "n_action_steps", default_action_chunk_size)

    # convert frame rate to delta timestamps in seconds
    # outputs an array of timestamps for each action step in the chunk
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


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


def compute_action_metrics(policy, batch):
    """
    Compare ground-truth actions with predicted actions.

    This function runs periodically during training to measure
    how accurately the policy predicts robot actions.
    """
    was_training = policy.training
    try:
        # Switch to infreence mode and clear queus
        policy.eval()
        policy.reset()

        # we dont need gradients
        with torch.inference_mode():
            # get actions
            predicted_actions = policy.predict_action_chunk(batch)
            target_actions = batch["action"]

            # Align dimensions
            T = min(predicted_actions.shape[1], target_actions.shape[1])
            A = min(predicted_actions.shape[2], target_actions.shape[2])

            # keep shared timestamps and dimensions of actions
            predicted_actions = predicted_actions[:, :T, :A].float()
            target_actions = target_actions[:, :T, :A].float()

            # MSE
            squared_error = (predicted_actions - target_actions).square()

            # MAE
            absolute_error = (predicted_actions - target_actions).abs()

            # Ignore padded timesteps, some seqs shorter than chunk
            action_is_pad = batch.get("action_is_pad")

            if action_is_pad is not None:
                mask = (~action_is_pad[:, :T]).unsqueeze(-1)
                mask = mask.expand_as(squared_error)

                denominator = mask.sum().clamp_min(1)

                mse = (squared_error * mask).sum() / denominator
                mae = (absolute_error * mask).sum() / denominator
            else:
                mse = squared_error.mean()
                mae = absolute_error.mean()

        return mse.item(), mae.item()

    finally:
        # continue training
        policy.train(was_training)


def optimize_cuda_configuration():

    assert torch.cuda.is_available(), "CUDA is unavailable!"

    # Identify GPU
    device = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)

    print(f"GPU: {device}")
    print(f"Compute Capability: {capability}")

    # Enable TF32 for compatible FP32 operations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Configure SDPA backends
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    # Report configuration
    print("Flash Attention:", torch.backends.cuda.flash_sdp_enabled())
    print("Memory Efficient:", torch.backends.cuda.mem_efficient_sdp_enabled())
    print("Math:", torch.backends.cuda.math_sdp_enabled())

    # Check BF16 support
    bf16_supported = torch.cuda.is_bf16_supported()
    print("BF16 Supported:", bf16_supported)

    return "cuda"


def save_lora_sp_checkpoint(
    policy: SmolVLAPolicy,
    preprocess,
    postprocess,
    save_dir: Path,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    opt_step: int = 0,
):
    tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    trainable_names = {
        name for name, param in policy.named_parameters() if param.requires_grad
    }
    trainable_state = {
        k: v.detach().cpu()
        for k, v in policy.state_dict().items()
        if k in trainable_names
    }
    torch.save(trainable_state, tmp_dir / "trainable_state.pt")

    policy.config.save_pretrained(tmp_dir)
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


def optimize_cuda_configuration():
    assert torch.cuda.is_available(), "CUDA is unavailable!"

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)

    print(f"GPU: {device_name}")
    print(f"Compute Capability: {capability}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    print("Flash Attention:", torch.backends.cuda.flash_sdp_enabled())
    print("Memory Efficient:", torch.backends.cuda.mem_efficient_sdp_enabled())
    print("Math:", torch.backends.cuda.math_sdp_enabled())

    bf16_supported = torch.cuda.is_bf16_supported()
    print("BF16 Supported:", bf16_supported)

    return torch.device("cuda")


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

    # lora sp specific losses
    task_losses: list[float] = field(default_factory=list)
    spec_losses: list[float] = field(default_factory=list)
    bal_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)

    peak_vram_gb: float = 0


def validate_smolvla(
    policy,
    episodes,
    validation_dataloader,
    validation_dataset_preprocessor,
    device_str: str,
) -> float:
    print("Validating Model", flush=True)
    DEVICE = torch.device(device=device_str)
    policy.to(DEVICE)
    was_training = policy.training
    try:
        policy.eval()

        total_loss = 0.0
        total_samples = 0
        with torch.inference_mode():
            for raw_batch in validation_dataloader:
                batch = validation_dataset_preprocessor(raw_batch)
                amp_context = (
                    torch.amp.autocast(
                        device_type=device_str,
                        dtype=torch.bfloat16,
                    )
                    if DEVICE.type == "cuda"
                    else nullcontext()
                )

                with amp_context:
                    loss, _ = policy.forward(batch)
                    # Weight batch loss by its number of samples
                    # Weight batch loss by its number of samples
                    batch_size = batch["action"].shape[0]

                    total_loss += loss.detach().float().item() * batch_size
                    total_samples += batch_size

            # return avg_val_loss
            avg_validation_loss = total_loss / max(1, total_samples)
            return avg_validation_loss
    finally:
        policy.train(was_training)


def test_smolvla(policy: SmolVLAPolicy, episodes, num_workers, device_str):
    test_meta_dataset = LeRobotDataset(DATASET_ID, episodes=episodes)

    test_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=episodes,
        delta_timestamps=build_delta_timestamps(
            policy.config,
            test_meta_dataset.fps,
        ),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device_str == "cuda"),
        drop_last=False,
    )

    test_preprocessor, _postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=test_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": device_str}},
    )

    test_stats = Evaluation_Statistics()

    total_loss = 0.0
    total_samples = 0

    total_mse = 0.0
    total_mae = 0.0

    # Switch to infreence mode and clear queus
    policy.eval()
    policy.reset()

    # we dont need gradients
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(test_dataloader):
            batch = test_preprocessor(raw_batch)

            # Mixed precision for CUDA, null context for macos
            amp_context = (
                torch.amp.autocast(
                    "cuda",
                    dtype=torch.bfloat16,
                )
                if device_str == "cuda"
                else nullcontext()
            )

            with amp_context:
                # Forward pass
                loss, _ = policy.forward(batch)

            loss_value = loss.detach().float().item()

            batch_size = batch["action"].shape[0]

            total_loss += loss_value * batch_size
            total_samples += batch_size

            test_stats.flow_matching_losses.append(loss_value)

            action_mse, action_mae = compute_action_metrics(
                policy,
                batch,
            )

            # Check if metrics are Python floats
            if isinstance(action_mse, torch.Tensor):
                action_mse = action_mse.item()

            if isinstance(action_mae, torch.Tensor):
                action_mae = action_mae.item()

            total_mse += action_mse * batch_size
            total_mae += action_mae * batch_size

            test_stats.action_mse_losses.append(action_mse)
            test_stats.action_mae_losses.append(action_mae)

            print(
                f"Test Batch {batch_index + 1}/{len(test_dataloader)} | "
                f"Loss: {loss_value:.6f} | "
                f"MSE: {action_mse:.6f} | "
                f"MAE: {action_mae:.6f}",
                flush=True,
            )
            # ######## NOTE PLEASE REMOVE THIS TO PROCEED WITH TRIANING
            # if batch_index == 10:
            #     break

    return test_stats


def dump_stats(
    train_stats: Evaluation_Statistics, test_stats: Evaluation_Statistics | None
):
    """ "
    Dump the Training and Testing Statistic Classes to a JSON file for analytics
    train_stats: Contains the Training and Validation Statistics (Validation Loss)
    test_stats: Contains the Testing Stats
    """

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    if train_stats is not None:
        with open(STATS_DIR / "lora_sp_train_evaluation_statistics.json", "a") as f:
            json.dump(vars(train_stats), f, indent=4)
    if test_stats is not None:
        with open(STATS_DIR / "lora_sp_test_evaluation_statistics.json", "a") as f:
            json.dump(vars(test_stats), f, indent=4)


def construct_smolvla_policy_lora_sp() -> SmolVLAPolicy:
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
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
            param.data = param.data.to(torch.bfloat16)
            param.requires_grad = True

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        trainable_state = torch.load(
            resume_dir / "trainable_state.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(trainable_state, strict=False)
        print(f"Loaded LoRA-SP weights from {resume_dir}", flush=True)

    return policy


def train_smolvla(
    policy: SmolVLAPolicy,
    train_episodes: list,
    val_episodes: list,
    num_workers: int,
    device_str: str,
) -> Evaluation_Statistics:
    training_stats = Evaluation_Statistics(total_steps=MAX_STEPS)

    opt_step = 0
    device = torch.device(device_str)
    register_signal_handlers()
    policy.config.n_action_steps = ACTION_STEPS

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        print(f"Found checkpoint to recover: {resume_dir}", flush=True)

    train_metadata = LeRobotDataset(DATASET_ID, episodes=train_episodes)
    train_delta_timestamps = build_delta_timestamps(
        policy.config, train_metadata.meta.fps
    )
    train_dataset = LeRobotDataset(
        DATASET_ID, episodes=train_episodes, delta_timestamps=train_delta_timestamps
    )

    train_preprocess, _train_postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=train_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    policy.to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    print(f"Trainable parameters: {trainable_count:,}", flush=True)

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
            print(f"Restored full state at step {opt_step}.", flush=True)
        else:
            opt_step = int(resume_dir.name.split("_", 1)[1])
            scheduler.last_epoch = opt_step
            for param_group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                param_group["lr"] = lr
            print(
                f"Recovered checkpoint at step {opt_step} "
                f"(LR={optimizer.param_groups[0]['lr']:.2e}, fresh optimizer state).",
                flush=True,
            )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    validation_metadata = LeRobotDataset(DATASET_ID, episodes=val_episodes)
    validation_delta_time_steps = build_delta_timestamps(
        policy.config, validation_metadata.meta.fps
    )
    validation_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=val_episodes,
        delta_timestamps=validation_delta_time_steps,
    )

    validation_preprocess, _val_postprocess = make_pre_post_processors(
        policy.config,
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

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    accum_task_loss = 0.0
    accum_spec_loss = 0.0
    accum_bal_loss = 0.0
    accum_z_loss = 0.0

    msp_modules = [m for m in policy.modules() if isinstance(m, LoraMSPLinear)]

    print(
        f"Starting LoRA-SP training from step {opt_step} to {MAX_STEPS}...", flush=True
    )
    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        for raw_batch in train_dataloader:
            if opt_step >= MAX_STEPS or _STOP_REQUESTED:
                break

            batch = train_preprocess(raw_batch)
            for k, v in batch.items():
                if torch.is_tensor(v) and v.device != device:
                    batch[k] = v.to(device)

            amp_context = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else nullcontext()
            )

            with amp_context:
                outputs = policy.forward(batch)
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

                total_loss = loss + 1e-2 * spec_loss + 1e-3 * bal_loss + 1e-2 * z_loss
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

            training_stats.flow_matching_losses.append(loss_value)
            training_stats.scaled_losses.append(scaled_val)

            micro_step += 1
            if micro_step % GRAD_ACCUM_STEPS == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_params, max_norm=1.0
                ).item()
                training_stats.grad_norms.append(grad_norm)

                current_lr = scheduler.get_last_lr()[0]
                training_stats.learning_rates.append(current_lr)

                training_stats.task_losses.append(accum_task_loss)
                training_stats.spec_losses.append(accum_spec_loss)
                training_stats.bal_losses.append(accum_bal_loss)
                training_stats.z_losses.append(accum_z_loss)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                opt_step += 1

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

                    print(
                        f"Step {opt_step}/{MAX_STEPS} | "
                        f"Flow-Matching Loss: {avg_loss:.4f} | "
                        f"Running Loss: {running_loss:.4f} | "
                        f"spec={accum_spec_loss:.4f} bal={accum_bal_loss:.4f} z={accum_z_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Grad Norm: {grad_norm:.4f} | "
                        f"Peak VRAM: {peak_vram_gb:.2f} GB",
                        flush=True,
                    )
                    running_loss = 0.0

                if opt_step % 250 == 0:
                    action_mse, action_mae = compute_action_metrics(
                        policy, batch, device
                    )
                    training_stats.action_mae_losses.append(action_mae)
                    training_stats.action_mse_losses.append(action_mse)
                    training_stats.action_metric_count += 1
                    print(
                        f"Action MSE: {action_mse:.6f} | Action MAE: {action_mae:.6f}",
                        flush=True,
                    )

                if opt_step % 1000 == 0:
                    val_average_loss = validate_smolvla(
                        policy,
                        val_episodes,
                        validation_dataloader,
                        validation_preprocess,
                        device_str,
                        device,
                        num_workers,
                    )
                    training_stats.avg_val_losses.append(val_average_loss)

                accum_task_loss = 0.0
                accum_spec_loss = 0.0
                accum_bal_loss = 0.0
                accum_z_loss = 0.0

                if opt_step % SAVE_EVERY_STEPS == 0 or _STOP_REQUESTED:
                    save_lora_sp_checkpoint(
                        policy,
                        train_preprocess,
                        _train_postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                    )
                    if _STOP_REQUESTED:
                        print("Cleanly exited after emergency checkpoint.", flush=True)
                        training_stats.total_steps = opt_step
                        return training_stats

    training_stats.total_steps = opt_step
    return training_stats


def main():
    device = optimize_cuda_configuration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)

    meta_ds = LeRobotDataset(DATASET_ID)
    if EPISODES is not None:
        selected_episodes = np.array(EPISODES)
    else:
        all_episodes = np.arange(meta_ds.meta.total_episodes)
        selected_episodes = np.random.default_rng(SPLIT_SEED).permutation(all_episodes)

    n_eps = len(selected_episodes)
    train_end = max(1, int(0.80 * n_eps))
    val_end = max(train_end + 1, int(0.90 * n_eps)) if n_eps >= 3 else train_end
    train_episodes = selected_episodes[:train_end].tolist()
    val_episodes = selected_episodes[train_end:val_end].tolist() or train_episodes[:1]
    test_episodes = selected_episodes[val_end:].tolist() or train_episodes[:1]

    policy = construct_smolvla_policy_lora_sp().to(device)
    test_stats = test_smolvla(policy, test_episodes, num_workers=2, device_str="cuda")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    train_stats = train_smolvla(
        policy=policy,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        num_workers=4,
        device_str="cuda",
    )
    dump_stats(train_stats, test_stats)


if __name__ == "__main__":
    main()
