import json
import math
import os
import shutil  # add to top imports
import signal
import sys
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"


# Paramters for Training
BATCH_SIZE = 10  # set to a higher value like 15
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 6000  # to a higher value like 5000 or 10000
WARMUP_STEPS = 500  # NUMBER OF warmup steps for learning rate
SPLIT_SEED = 43  # set to random number
SAVE_EVERY_STEPS = 500  # 2500 takes too long about 20 minutes
LOG_EVERY_STEPS = 50
VALIDATION_LOSS_INTERVAL = 2000  # how often to run validation
ACTION_METRIC_LOSS_INTERVAL = (
    250  # how often to log action chunk loss against ground truth
)
MAX_NUM_WORKERS = 0
ACTION_CHUNK_SIZE = 50

LORA_R = 64
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 1e-4

OUTPUT_DIR = Path(f"./outputs/smolvla_lora_{LORA_R}_libero_train")


# Signal handling
_STOP_REQUESTED = False


DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
# EPISODES = [0, 1, 2, 3] if DRY_RUN else None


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
        policy.reset()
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
    router_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)
    spectral_loss: list[float] = field(default_factory=list)
    balance_loss: list[float] = field(default_factory=list)

    # performance statistics
    peak_vram_gb: float = 0


def construct_smolvla_policy_lora(rank: int) -> SmolVLAPolicy:
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    smolva_policy = SmolVLAPolicy.from_pretrained(MODEL_ID)

    # initinlize model for lora
    lora_config = LoraConfig(
        r=rank,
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

    # Pure LoRA only (in construct_smolvla_policy_lora)
    for p in smolva_policy.parameters():
        p.requires_grad = False

    smolva_policy.model.vlm_with_expert = get_peft_model(
        smolva_policy.model.vlm_with_expert, lora_config
    )
    smolva_policy.model.vlm_with_expert.print_trainable_parameters()

    return smolva_policy


def save_lora_checkpoint(
    policy: SmolVLAPolicy,
    preprocess,
    postprocess,
    save_dir: Path,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    opt_step: int = 0,
    training_stats: Evaluation_Statistics | None = None,
    running_loss: float = 0.0,
    running_loss_count: int = 0,
):
    tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    policy.model.vlm_with_expert.save_pretrained(tmp_dir / "lora_adapter")
    policy.config.save_pretrained(tmp_dir)
    preprocess.save_pretrained(tmp_dir)
    postprocess.save_pretrained(tmp_dir)

    if optimizer is not None and scheduler is not None:
        training_state = {
            "opt_step": opt_step,
            "training_stats": vars(training_stats)
            if training_stats is not None
            else None,
            "running_loss": running_loss,
            "running_loss_count": running_loss_count,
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

    print(f"Saved LoRA checkpoint to {save_dir} (step {opt_step})", flush=True)


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None

    candidates = []
    for path in output_dir.iterdir():
        if not path.is_dir():
            continue
        if path.name == "checkpoint_final":
            if not (path / "training_state.pt").is_file():
                continue
            state = torch.load(
                path / "training_state.pt", map_location="cpu", weights_only=True
            )
            step = int(state["opt_step"])
        elif path.name.startswith("step_") and path.name[5:].isdigit():
            step = int(path.name[5:])
        else:
            continue
        adapter = path / "lora_adapter"
        if (
            (path / "training_state.pt").is_file()
            and (adapter / "adapter_config.json").is_file()
            and (
                (adapter / "adapter_model.safetensors").is_file()
                or (adapter / "adapter_model.bin").is_file()
            )
        ):
            candidates.append((step, path.name == "checkpoint_final", path))

    return max(candidates)[2] if candidates else None


def load_lora_checkpoint(policy, optimizer, scheduler, resume_dir: Path):
    # Load into existing adapter parameters; do not replace the module,
    # since the optimizer already holds references to those parameters.
    state = torch.load(
        resume_dir / "training_state.pt", map_location="cpu", weights_only=True
    )
    adapter = policy.model.vlm_with_expert
    weights = load_peft_weights(str(resume_dir / "lora_adapter"), device="cpu")
    result = set_peft_model_state_dict(adapter, weights, adapter_name="default")
    missing_lora = [key for key in result.missing_keys if "lora_" in key]
    if missing_lora or result.unexpected_keys:
        raise RuntimeError(
            f"Incompatible LoRA checkpoint: missing={missing_lora}, unexpected={result.unexpected_keys}"
        )

    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state(state["cuda_rng_state"])

    print(f"Resumed checkpoint {resume_dir} at step {state['opt_step']}", flush=True)
    return state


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
    policy.config.n_action_steps = 10

    # Load LIBERO dataset
    meta_dataset = LeRobotDataset(DATASET_ID, episodes=train_episodes)
    delta_timestamps = build_delta_timestamps(policy.config, meta_dataset.fps)
    train_dataset = LeRobotDataset(
        DATASET_ID, episodes=train_episodes, delta_timestamps=delta_timestamps
    )

    # Build preprocessor/postprocessor
    train_preprocess, _postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=train_dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    policy.to(DEVICE)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-4)

    def lr_lambda(step: int):
        """
        Linear warmup for the first WARMUP_STEPS, then cosine decay to 0.1 * initial_lr at MAX_STEPS.
        """
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device_str == "cuda",
        drop_last=True,
    )

    # Validation Dataloader
    validation_meta_dataset = LeRobotDataset(DATASET_ID, episodes=val_episodes)
    # validation_delta_timestamps = build_delta_timestamps(
    #     policy.config, validation_meta_dataset.fps
    # )
    validation_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=val_episodes,
        delta_timestamps=build_delta_timestamps(
            policy.config, validation_meta_dataset.fps
        ),
    )

    DEVICE = torch.device(device=device_str)
    # Build preprocessor/postprocessor
    val_preprocessor, _val_postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=validation_dataset.meta.stats,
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

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    running_loss_count = 0

    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        state = load_lora_checkpoint(policy, optimizer, scheduler, resume_dir)
        opt_step = int(state["opt_step"])
        if state.get("training_stats") is not None:
            training_stats = Evaluation_Statistics(**state["training_stats"])
            action_steps = training_stats.action_metric_count
        else:
            print(
                "Checkpoint has no saved metric history; metrics restart here.",
                flush=True,
            )
        running_loss = state.get("running_loss", 0.0)
        running_loss_count = state.get("running_loss_count", 0)
        del state

    print(f"Starting LoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)
    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        # iterate over batches of robot demonstrations
        for raw_batch in train_dataloader:
            # Used for basic inference
            # additionally used for comparing action chunk vs ground truth actions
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

                if _STOP_REQUESTED:
                    save_lora_checkpoint(
                        policy,
                        train_preprocess,
                        _postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                        training_stats=training_stats,
                        running_loss=running_loss,
                        running_loss_count=running_loss_count,
                    )

                    training_stats.total_steps = opt_step
                    dump_stats(train_stats=training_stats, test_stats=None)
                    print("Cleanly exited after emergency checkpoint.", flush=True)

                    return training_stats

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
                    avg_loss = running_loss / max(1, running_loss_count)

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
                if opt_step % ACTION_METRIC_LOSS_INTERVAL == 0:
                    """
                        Compare gt with actions taken
                        we only compare flow matching expert
                        we pause executino and run inference on a batch once in a while
                    """
                    action_mse, action_mae = compute_action_metrics(policy, batch)

                    # append losses to list of losses
                    training_stats.action_mae_losses.append(action_mae)
                    training_stats.action_mse_losses.append(action_mse)
                    action_steps += 1
                    training_stats.action_metric_count = action_steps

                    print(
                        f"Action MSE: {action_mse:.6f} | Action MAE: {action_mae:.6f}",
                        flush=True,
                    )

                # Store hte validation_loss for every 1000 steps
                if opt_step % VALIDATION_LOSS_INTERVAL == 0 or opt_step == MAX_STEPS:
                    val_average_loss = validate_smolvla(
                        policy,
                        val_episodes,
                        validation_dataloader,
                        val_preprocessor,
                        device_str,
                    )
                    training_stats.avg_val_losses.append(val_average_loss)

                if opt_step % SAVE_EVERY_STEPS == 0:
                    save_lora_checkpoint(
                        policy,
                        train_preprocess,
                        _postprocess,
                        OUTPUT_DIR / f"step_{opt_step}",
                        optimizer=optimizer,
                        scheduler=scheduler,
                        opt_step=opt_step,
                        training_stats=training_stats,
                        running_loss=running_loss,
                        running_loss_count=running_loss_count,
                    )

            if opt_step >= MAX_STEPS:
                break
    training_stats.total_steps = opt_step
    save_lora_checkpoint(
        policy,
        train_preprocess,
        _postprocess,
        OUTPUT_DIR / "checkpoint_final",
        optimizer=optimizer,
        scheduler=scheduler,
        opt_step=opt_step,
        training_stats=training_stats,
        running_loss=running_loss,
        running_loss_count=running_loss_count,
    )
    return training_stats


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

        # avg_val_loss = total_loss / max(1, total_samples)

        # return avg_val_loss
    policy.train(was_training)
    avg_validation_loss = total_loss / max(1, total_samples)

    return avg_validation_loss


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


def evaluation_run(rank: int = 16):
    Path(f"outputs/training_{LORA_R}").mkdir(parents=True, exist_ok=True)
    cpu_count = os.cpu_count() or 1
    workers = min(cpu_count // 2, MAX_NUM_WORKERS)
    print("Workers ALlocated: ", workers)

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
    shuffled_episodes = rng.permutation(all_episodes)

    # 80 train / 10 val / 10 test split
    # no k fold cross validation as training takes a while, we also train in rl
    n = len(shuffled_episodes)

    train_end = int(0.80 * n)
    val_end = int(0.90 * n)

    train_episodes = shuffled_episodes[:train_end].tolist()
    validation_episodes = shuffled_episodes[train_end:val_end].tolist()
    test_episodes = shuffled_episodes[val_end:].tolist()

    print(f"Statistics of Dataset Evaluation: {n}")
    print(f"Training Total episodes: {n}")
    print(f"Train: {len(train_episodes)}")
    print(f"Validation: {len(validation_episodes)}")
    print(f"Test: {len(test_episodes)}")

    smolvla: SmolVLAPolicy = construct_smolvla_policy_lora(rank=rank)

    training_statistics: Evaluation_Statistics = train_smolvla(
        policy=smolvla,
        train_episodes=train_episodes,
        val_episodes=validation_episodes,
        num_workers=workers,
        device_str=device_str,
    )
    test_statistics = None
    if not _STOP_REQUESTED:
        test_statistics: Evaluation_Statistics = test_smolvla(
            policy=smolvla,
            episodes=test_episodes,
            num_workers=workers,
            device_str=device_str,
        )

    dump_stats(train_stats=training_statistics, test_stats=test_statistics)


def dump_stats(train_stats: Evaluation_Statistics, test_stats: Evaluation_Statistics):
    """
    Dump the Training and Testing Statistic Classes to a JSON file for analytics
    Write append
    """
    out_dir = Path(f"./outputs/training_{LORA_R}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if train_stats is not None:
        training_file = f"./outputs/training_{LORA_R}/lora_train_{LORA_R}_evaluation_statistics.jsonl"
        with open(training_file, "a") as f:
            json.dump(vars(test_stats), f)
            f.write("\n")
    if test_stats is not None:
        test_file = f"./outputs/training_{LORA_R}/lora_test_{LORA_R}_evaluation_statistics.jsonl"
        with open(test_file, "a") as f:
            json.dump(vars(test_stats), f)
            f.write("\n")


def main():
    # vary the rank
    evaluation_run(rank=LORA_R)


if __name__ == "__main__":
    main()
