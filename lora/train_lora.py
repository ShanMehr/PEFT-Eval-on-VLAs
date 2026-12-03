import math
import os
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
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

BASE_MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("./outputs/smolvla_qlora_libero_train")

BATCH_SIZE = 10  # set to a higher value like 15
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 10  # to a higher value like 5000 or 10000
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500
SPLIT_SEED = 43  # set to random number
SAVE_EVERY_STEPS = 1000  # 2500 takes too long about 20 minutes
LOG_EVERY_STEPS = 50

DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
# EPISODES = [0, 1, 2, 3] if DRY_RUN else None

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


# Signal handling
_STOP_REQUESTED = False


def build_delta_timestamps(policy_cfg, fps: float):
    # Calculate delta timestamps for action chunking
    # based on policy config and dataset fps

    # Detetermine chunk size from policy config
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        # if the action chunk is not initialized, use the default n_action_steps
        # otherwise we choose the action chunk to be 50, as per the default in SmolVLA paper
        default_action_chunk_size = 50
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
        policy.train()


def optimize_cuda_configuration():
    assert torch.cuda.is_available()  # wont fail but still...
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Flash attention
    print("Flash:", torch.backends.cuda.flash_sdp_enabled())
    print("Memory efficient:", torch.backends.cuda.mem_efficient_sdp_enabled())
    print("Math:", torch.backends.cuda.math_sdp_enabled())

    torch.nn.functional.scaled_dot_product_attention

    # tensor cores for Lovelace+
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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

    # performance statistics
    peak_vram_gb: float = 0


def train_smolvla(episodes: list):
    training_stats = Evaluation_Statistics()
    # Config and Device setup
    os.cpu_count()
    MODEL_ID = "HuggingFaceVLA/smolvla_libero"
    DATASET_ID = "lerobot/libero"  # Drop-in replacement dataset

    # current iteration of training loop optimizer
    opt_step = 0
    action_steps = 0
    cpu_count = os.cpu_count() or 1
    workers = cpu_count // 2

    device_str = (
        optimize_cuda_configuration()
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    DEVICE = torch.device(device=device_str)

    # Load pretrained base policy
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)

    # only use 10 action steps of the action chunk, chunk size is typically 50
    policy.config.n_action_steps = 10

    # Load LIBERO dataset
    meta_dataset = LeRobotDataset(DATASET_ID, episodes=episodes)
    delta_timestamps = build_delta_timestamps(policy.config, meta_dataset.fps)
    dataset = LeRobotDataset(
        DATASET_ID, episodes=episodes, delta_timestamps=delta_timestamps
    )

    # Build preprocessor/postprocessor
    preprocess, _postprocess = make_pre_post_processors(
        policy.config,
        BASE_MODEL_ID,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    # Note copied from qlora section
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

    policy.to(DEVICE)
    policy.model.vlm_with_expert.print_trainable_parameters()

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

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        pin_memory=device_str == "cuda",
        drop_last=True,
    )

    # Checkpointing Code
    # if resume_dir is not None:
    #     pass

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    running_loss_count = 0

    print(f"Starting LoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)
    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        # iterate over batches of robot demonstrations
        for raw_batch in dataloader:
            # Used for basic inference
            # additionally used for comparing action chunk vs ground truth actions
            batch = preprocess(raw_batch)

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

            if opt_step >= MAX_STEPS:
                break

    training_stats.total_steps = opt_step
    return training_stats


def validation_smolvla(episodes: list):
    pass


def test_smolva(episodes: list):
    pass


def main():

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

    training_statistics: Evaluation_Statistics = train_smolvla(episodes=train_episodes)
    validation_statistics: Evaluation_Statistics = validation_smolvla(
        episodes=validation_episodes
    )
    test_statistics: Evaluation_Statistics = test_smolva(episodes=test_episodes)

    print(training_statistics, validation_statistics, test_statistics)


if __name__ == "__main__":
    main()
