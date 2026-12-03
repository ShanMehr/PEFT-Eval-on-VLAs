import json
import math
import os
import shutil
import signal
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from torch.utils.data import DataLoader

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("./outputs/smolvla_qlora_libero_train")

BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 20
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500
SPLIT_SEED = 43  # set to random number
SAVE_EVERY_STEPS = 1000  # 2500 takes too long about 20 minutes
LOG_EVERY_STEPS = 50
ACTION_STEPS = 10

DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
EPISODES = [0, 1, 2, 3] if DRY_RUN else None

if DRY_RUN:
    OUTPUT_DIR = Path("./outputs/smolvla_qlora_dry_run")
    BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 2
    MAX_STEPS = 20
    WARMUP_STEPS = 5
    SAVE_EVERY_STEPS = 20
    LOG_EVERY_STEPS = 5

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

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


def replace_linear_with_4bit(
    module: nn.Module, skip_prefixes: tuple[str, ...], prefix: str = ""
):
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
        else:
            replace_linear_with_4bit(child, skip_prefixes, full_name)


def build_delta_timestamps(policy_cfg, fps: float):
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        chunk_size = getattr(policy_cfg, "n_action_steps", 50)
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """
    Find the highest-step checkpoint
    (supports both old checkpoint method and new checkpoint method).
    """
    if not output_dir.exists():
        return None

    candidates = []
    for path in output_dir.iterdir():
        if not path.is_dir() or not path.name.startswith("step_"):
            continue
        if (
            not (path / "lora_adapter").exists()
            or not (path / "trainable_heads.pt").exists()
        ):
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

def save_qlora_checkpoint(
    policy: SmolVLAPolicy,
    preprocess,
    postprocess,
    save_dir: Path,
    optimizer: torch.optim.Optimizer | None = None,  # save AdamW states
    scheduler: torch.optim.lr_scheduler.LRScheduler
    | None = None,  # save schedule states
    opt_step: int = 0,
):
    tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    policy.model.vlm_with_expert.save_pretrained(tmp_dir / "lora_adapter")

    head_state = {
        k: v.detach().cpu()
        for k, v in policy.state_dict().items()
        if any(k.startswith(p) for p in TRAINABLE_HEAD_PREFIXES)
    }
    torch.save(head_state, tmp_dir / "trainable_heads.pt")

    policy.config.save_pretrained(tmp_dir)
    preprocess.save_pretrained(tmp_dir)
    postprocess.save_pretrained(tmp_dir)

    if optimizer is not None and scheduler is not None:
        training_state = {
            "opt_step": opt_step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None,
        }
        torch.save(training_state, tmp_dir / "training_state.pt")

    if save_dir.exists():
        shutil.rmtree(save_dir)
    tmp_dir.rename(save_dir)

    print(f"Saved QLoRA checkpoint to {save_dir} (step {opt_step})", flush=True)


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

    return torch.device("cuda")


@dataclass
class Evaluation_Statistics:
    # Running Stats
    avg_loss: float = 0
    total_steps: int = MAX_STEPS
    action_metric_count: int = 0

    # time series stats
    action_mse_losses: list[float] = field(default_factory=list)
    action_mae_losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)
    flow_matching_losses: list[float] = field(default_factory=list)
    scaled_losses: list[float] = field(default_factory=list)
    avg_val_losses: list[float] = field(default_factory=list)

    # performance statistics
    peak_vram_gb: float = 0


def compute_action_metrics(policy, batch, device):
    """
    Compare ground-truth actions with predicted actions.

    This function runs periodically during training to measure
    how accurately the policy predicts robot actions.
    """
    print("Computing Action Metrics")
    try:
        # Switch to infreence mode and clear queus
        policy.eval()
        policy.reset()

        # we dont need gradients
        with torch.inference_mode():
            # get actions

            amp_context = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else nullcontext()
            )

            with amp_context:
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
        policy.train()


def validate_smolvla(
    policy,
    episodes,
    validation_dataloader,
    validation_dataset_preprocessor,
    device_str: str,
    #device: str, Duplicate I think
    workers: int = 0,
) -> float:
    print("Validating Model", flush=True)
    DEVICE = torch.device(device=device_str)
    policy.to(DEVICE)
    was_training = policy.training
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

            avg_val_loss = total_loss / max(1, total_samples)

            return avg_val_loss
    policy.train(was_training)
    avg_validation_loss = total_loss / max(1, total_samples)

    return avg_validation_loss


def test_smolvla(policy: SmolVLAPolicy, episodes, num_workers, device_str):
    test_meta_dataset = LeRobotDataset(DATASET_ID, episodes=episodes)
    DEVICE = torch.device(device=device_str)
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
        preprocessor_overrides={"device_processor": {"device": DEVICE}},
    )

    test_stats = Evaluation_Statistics()

    total_loss = 0.0
    total_samples = 0

    total_mse = 0.0
    total_mae = 0.0

    policy.eval()

    # Switch to infreence mode and clear queus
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
                if DEVICE.type == "cuda"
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
                policy, batch, torch.device(device=device_str)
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


def dump_stats(train_stats: Evaluation_Statistics, test_stats: Evaluation_Statistics):
    """ "
    Dump the Training and Testing Statistic Classes to a JSON file for analytics
    train_stats: Contains the Training and Validation Statistics (Validation Loss)
    test_stats: Contains the Testing Stats
    """
    if train_stats:
        with open("./qlora_train_evaluation_statistics.json", "w") as f:
            json.dump(vars(train_stats), f, indent=4)
    if test_stats:
        with open("./qlora_test_evaluation_statistics.json", "w") as f:
            json.dump(vars(train_stats), f, indent=4)


def construct_smolvla_policy_qlora(rank: int) -> SmolVLAPolicy:
    # Load pretrained base policy
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
    policy.config.n_action_steps = 10

    # Quantize to 4 bit
    print("Quantizing backbone Linear layers to 4-bit NF4...", flush=True)
    replace_linear_with_4bit(policy, skip_prefixes=TRAINABLE_HEAD_PREFIXES)

    #  Freeze all parametres precedeing attention head
    for param in policy.parameters():
        param.requires_grad = False

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        policy.model.vlm_with_expert = PeftModel.from_pretrained(
            policy.model.vlm_with_expert,
            resume_dir / "lora_adapter",
            is_trainable=True,
        )
        head_state = torch.load(
            resume_dir / "trainable_heads.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(head_state, strict=False)
    else:
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=LORA_DROPOUT,
            bias="none",
        )
        policy.model.vlm_with_expert = get_peft_model(
            policy.model.vlm_with_expert, lora_config
        )

    for name, param in policy.named_parameters():
        if any(name.startswith(p) for p in TRAINABLE_HEAD_PREFIXES):
            param.data = param.data.to(torch.bfloat16)
            param.requires_grad = True

    return policy


def train_smolvla(
    policy: SmolVLAPolicy,
    train_episodes: list,
    val_episodes: list,
    num_workers: int,
    device_str: str,
) -> Evaluation_Statistics:
    training_stats = Evaluation_Statistics()

    # Config and Device setup
    # current iteration of training loop optimizer
    opt_step = 0
    action_steps = 0
    DEVICE = torch.device(device=device_str)
    # handle hive signal, we only really care about training, cause that takes the longest
    register_signal_handlers()
    # only use 10 action steps of the action chunk, chunk size is typically 50
    policy.config.n_action_steps = ACTION_STEPS

    # resume from latest from output_{step_count}
    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        print(f"Found checkpoint to recover: {resume_dir}", flush=True)

    """
        INITIALIZE TRAINING DATALOADER, DATASET
    """

    # Load LIBERO dataset for training
    train_metadata = LeRobotDataset(DATASET_ID, episodes=train_episodes)
    train_delta_timestamps = build_delta_timestamps(policy.config, train_metadata.fps)
    train_dataset = LeRobotDataset(
        DATASET_ID, episodes=train_episodes, delta_timestamps=train_delta_timestamps
    )

    # Build preprocessor/postprocessor
    train_preprocess, _train_postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=train_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    policy.to(DEVICE)
    policy.model.vlm_with_expert.print_trainable_parameters()

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-4)

    def lr_lambda(step: int):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if resume_dir is not None:
        # Not present in initial training run
        state_file = resume_dir / "training_state.pt"
        if state_file.exists():
            train_state = torch.load(state_file, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(train_state["optimizer"])
            scheduler.load_state_dict(train_state["scheduler"])
            opt_step = train_state["opt_step"]
            # store the rng state seed of the cuda gpu stochastic operations
            torch.set_rng_state(train_state["cpu_rng_state"])

            # dataloader has some rng, try to use that in training
            if train_state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(train_state["cuda_rng_state"])
            print(f"Restored full state at step {opt_step}.", flush=True)
        else:
            # Sadly we got to work with limited information from previous script
            # we do not have access to optimizer,schedule or training state
            opt_step = int(resume_dir.name.split("_", 1)[1])
            scheduler.last_epoch = opt_step
            for param_group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                param_group["lr"] = lr
            print(
                f"Recovered checkpoint with old method at step {opt_step} "
                f"(LR={optimizer.param_groups[0]['lr']:.2e}, fresh optimizer state).",
                flush=True,
            )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device_str == "cuda",
        drop_last=True,
    )

    """
        VALIDATION DATALOADERS
    """

    # Load LIBERO dataset for training
    validation_metadata = LeRobotDataset(DATASET_ID, episodes=val_episodes)
    validation_delta_time_steps = build_delta_timestamps(
        policy.config, train_metadata.fps
    )
    validation_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=val_episodes,
        delta_timestamps=validation_delta_time_steps,
    )

    # Build preprocessor/postprocessor
    validation_preprocess, _val_postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=validation_metadata.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device_str == "cuda",
        drop_last=False,
    )

    """
        START TRAINING
    """

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    running_loss_count = 0

    print(f"Starting QLoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)
    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        for raw_batch in train_dataloader:
            batch = train_preprocess(raw_batch)

            flow_matching_loss: float = 0
            scaled_loss: float = 0

            # set no context when on macos
            amp_context = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if DEVICE.type == "cuda"
                else nullcontext()
            )

            with amp_context:
                flow_matching_loss, _ = policy.forward(batch)
                scaled_loss = flow_matching_loss / GRAD_ACCUM_STEPS

            # backprpopagate
            scaled_loss.backward()

            # Store Trinaing Stats
            loss_value = flow_matching_loss.detach().item()
            running_loss += loss_value

            # add to training stats
            training_stats.flow_matching_losses.append(loss_value)
            running_loss_count += 1

            # scaled_loss_value = scaled_loss.detach().item()
            # training_stats.scaled_losses.append(scaled_loss_value)

            # UPDATE MICRO STEP
            micro_step += 1
            if micro_step % GRAD_ACCUM_STEPS == 0:
                # Grad_norm
                # Clip gradients and capture the total norm to evaluate grad stability
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_params, max_norm=1.0
                )

                # Store Grad norms
                training_stats.grad_norms.append(grad_norm.item())

                # store the learning rate
                current_lr = scheduler.get_last_lr()[0]
                training_stats.learning_rates.append(current_lr)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                # PROGRESS THE OPTIMIZER
                opt_step += 1

                if opt_step % LOG_EVERY_STEPS == 0:
                    if DEVICE.type == "cuda":
                        peak_vram_gb = torch.cuda.max_memory_allocated(DEVICE) / (
                            1024**3
                        )
                        torch.cuda.reset_peak_memory_stats(DEVICE)
                    else:
                        peak_vram_gb = 0.0

                    # store the current learning rate
                    # current_lr = scheduler.get_last_lr()[0]
                    avg_loss = running_loss / (LOG_EVERY_STEPS * GRAD_ACCUM_STEPS)

                    # accumulate som stats
                    training_stats.peak_vram_gb = peak_vram_gb
                    training_stats.avg_loss = avg_loss

                    # Log statistics we have collected so far to stdout
                    print(
                        f"Step {opt_step}/{MAX_STEPS} | "
                        f"Flow-Matching Loss: {avg_loss:.4f} | "
                        f"Running Loss: {running_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Gradient Norm: {grad_norm:.2f} GB",
                        f"Peak VRAM: {peak_vram_gb:.2f} GB",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_loss_count = 0

                # TODO: aggregate these states in a graph and save to disk
                if opt_step % 250 == 0:
                    """
                        Compare gt with actions taken
                        we only compare flow matching expert
                        we pause executino and run inference on a batch once in a while
                    """
                    print("Computing Action Metrics")
                    action_mse, action_mae = compute_action_metrics(policy, batch)

                    # append losses to list of losses
                    training_stats.action_mae_losses.append(action_mae)
                    training_stats.action_mse_losses.append(action_mse)
                    action_steps += 1
                    training_stats.action_steps = action_steps

                    print(
                        f"Action MSE: {action_mse:.6f} | Action MAE: {action_mae:.6f}",
                        flush=True,
                    )

                # Store hte validation_loss for every 1000 steps
                if opt_step % 1000 == 0:
                    val_average_loss = validate_smolvla(
                        policy,
                        val_episodes,
                        validation_dataloader,
                        validation_preprocess,
                        device_str,
                        num_workers,
                    )
                    training_stats.avg_val_losses.append(val_average_loss)

                if opt_step % SAVE_EVERY_STEPS == 0:
                    save_qlora_checkpoint(
                        policy,
                        train_preprocess,
                        _train_postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                    )

                # SIGTERM/SIGWARN before SIGKILL (interactive sessions)
                if _STOP_REQUESTED:
                    save_qlora_checkpoint(
                        policy,
                        train_preprocess,
                        _train_postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                    )
                    print("Cleanly exited after emergency checkpoint.", flush=True)
                    return

            if opt_step >= MAX_STEPS:
                break

    training_stats.total_steps = opt_step
    return training_stats


def train_smolvla_old():
    assert torch.cuda.is_available(), "QLoRA training requires a CUDA GPU."
    register_signal_handlers()
    DEVICE = torch.device("cuda")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # resume from latest from output_{step_count}
    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        print(f"Found checkpoint to recover: {resume_dir}", flush=True)

    # Load pretrained base policy
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
    policy.config.n_action_steps = 10

    # Load LIBERO dataset
    temp_ds = LeRobotDataset(DATASET_ID, episodes=EPISODES)
    delta_timestamps = build_delta_timestamps(policy.config, temp_ds.fps)
    dataset = LeRobotDataset(
        DATASET_ID, episodes=EPISODES, delta_timestamps=delta_timestamps
    )

    # Build preprocessor/postprocessor
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    # Quantize to 4 bit
    print("Quantizing backbone Linear layers to 4-bit NF4...", flush=True)
    replace_linear_with_4bit(policy, skip_prefixes=TRAINABLE_HEAD_PREFIXES)

    for param in policy.parameters():
        param.requires_grad = False

    if resume_dir is not None:
        policy.model.vlm_with_expert = PeftModel.from_pretrained(
            policy.model.vlm_with_expert,
            resume_dir / "lora_adapter",
            is_trainable=True,
        )
        head_state = torch.load(
            resume_dir / "trainable_heads.pt", map_location="cpu", weights_only=True
        )
        policy.load_state_dict(head_state, strict=False)
    else:
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=LORA_DROPOUT,
            bias="none",
        )
        policy.model.vlm_with_expert = get_peft_model(
            policy.model.vlm_with_expert, lora_config
        )

    for name, param in policy.named_parameters():
        if any(name.startswith(p) for p in TRAINABLE_HEAD_PREFIXES):
            param.data = param.data.to(torch.bfloat16)
            param.requires_grad = True

    policy.to(DEVICE)
    policy.model.vlm_with_expert.print_trainable_parameters()

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-4)

    def lr_lambda(step: int):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    opt_step = 0
    if resume_dir is not None:
        # Not present in initial training run
        state_file = resume_dir / "training_state.pt"
        if state_file.exists():
            train_state = torch.load(state_file, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(train_state["optimizer"])
            scheduler.load_state_dict(train_state["scheduler"])
            opt_step = train_state["opt_step"]
            # store the rng state seed of the cuda gpu stochastic operations
            torch.set_rng_state(train_state["cpu_rng_state"])

            # dataloader has some rng, try to use that in training
            if train_state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(train_state["cuda_rng_state"])
            print(f"Restored full state at step {opt_step}.", flush=True)
        else:
            # Sadly we got to work with limited information from previous script
            # we do not have access to optimizer,schedule or training state
            opt_step = int(resume_dir.name.split("_", 1)[1])
            scheduler.last_epoch = opt_step
            for param_group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
                param_group["lr"] = lr
            print(
                f"Recovered checkpoint with old method at step {opt_step} "
                f"(LR={optimizer.param_groups[0]['lr']:.2e}, fresh optimizer state).",
                flush=True,
            )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    RENAME_MAP = {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }

    print(f"Starting QLoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)
    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        for raw_batch in dataloader:
            batch = preprocess(raw_batch)

            for src_key, dst_key in RENAME_MAP.items():
                if src_key in batch and dst_key not in batch:
                    batch[dst_key] = batch[src_key]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # TODO: Keep track of this loss
                loss, _ = policy.forward(batch)
                scaled_loss = loss / GRAD_ACCUM_STEPS

            scaled_loss.backward()
            running_loss += loss.item()
            micro_step += 1

            if micro_step % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % LOG_EVERY_STEPS == 0:
                    avg_loss = running_loss / (LOG_EVERY_STEPS * GRAD_ACCUM_STEPS)
                    vram_gb = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)
                    print(
                        f"Step {opt_step}/{MAX_STEPS} | "
                        f"Flow-Matching Loss: {avg_loss:.4f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                        f"Peak VRAM: {vram_gb:.2f} GB",
                        flush=True,
                    )
                    running_loss = 0.0

                if opt_step % SAVE_EVERY_STEPS == 0:
                    save_qlora_checkpoint(
                        policy,
                        preprocess,
                        postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                    )

                # SIGTERM/SIGWARN before SIGKILL (interactive sessions)
                if _STOP_REQUESTED:
                    save_qlora_checkpoint(
                        policy,
                        preprocess,
                        postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                    )
                    print("Cleanly exited after emergency checkpoint.", flush=True)
                    return

                if opt_step >= MAX_STEPS:
                    break

    save_qlora_checkpoint(
        policy,
        preprocess,
        postprocess,
        OUTPUT_DIR / "checkpoint_final",
        optimizer=optimizer,
        scheduler=scheduler,
        opt_step=opt_step,
    )


def evaluation_run(rank: int = 16):

    cpu_count = os.cpu_count() or 1
    workers = cpu_count // 2

    device_str = (
        optimize_cuda_configuration()
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load metadata
    meta_dataset = LeRobotDataset(DATASET_ID)
    # Get all episode IDs
    all_episodes = np.arange(meta_dataset.meta.total_episodes)

    # Reproducible shuffle by SEED
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled_episodes = rng.permutation(all_episodes) # rng.permutation is unstratified i.e it's not mix up episodes for all the tasks it should take 50 episodes(or so) per task libero suite
    # 80 train / 10 val / 10 test split
    # no k fold cross validation as training takes a while, we also train in rl
    #n = len(shuffled_episodes)

    #train_end = int(0.80 * n)
    #val_end = int(0.90 * n)

    #train_episodes = shuffled_episodes[:train_end].tolist()
    #validation_episodes = shuffled_episodes[train_end:val_end].tolist()
    #test_episodes = shuffled_episodes[val_end:].tolist()

    for ep_idx, ep_info in enumerate(meta_dataset.meta.episodes):
        task_id = (
            ep_info["tasks"][0]
            if isinstance(ep_info.get("tasks"), list)
            else ep_info.get("task_index", 0)
        )
        episodes_by_task[task_id].append(ep_idx)

    train_episodes, validation_episodes, test_episodes = [], [], []
    for task_id, ep_list in sorted(episodes_by_task.items()):
        perm = rng.permutation(ep_list)
        n_task = len(perm)
        t_end = int(0.80 * n_task)
        v_end = int(0.90 * n_task)
        train_episodes.extend(perm[:t_end].tolist())
        validation_episodes.extend(perm[t_end:v_end].tolist())
        test_episodes.extend(perm[v_end:].tolist())

    print(f"Statistics of Dataset Evaluation: {n}")
    print(f"Training Total episodes: {n}")
    print(f"Train: {len(train_episodes)}")
    print(f"Validation: {len(validation_episodes)}")
    print(f"Test: {len(test_episodes)}")

    smolvla: SmolVLAPolicy = construct_smolvla_policy_qlora(rank=rank)
    DEVICE = torch.device(device=device_str)
    smolvla.to(device=DEVICE)

    # training_statistics: Evaluation_Statistics = train_smolvla(
    #     smolvla,
    #     train_episodes=train_episodes,
    #     val_episodes=validation_episodes,
    #     num_workers=workers,
    #     device_str=device_str,
    # )
    test_statistics: Evaluation_Statistics = test_smolvla(
        smolvla, episodes=test_episodes, num_workers=workers, device_str=device_str
    )

    # test_statistics = None
    training_statistics = None
    dump_stats(train_stats=training_statistics, test_stats=test_statistics)


def main():
    # vary the rank
    evaluation_run(rank=LORA_R)
    # train_smolvla_old()


if __name__ == "__main__":
    main()
