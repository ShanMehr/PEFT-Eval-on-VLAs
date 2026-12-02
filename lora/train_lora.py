import math
import os
import sys
import warnings
from pathlib import Path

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

BATCH_SIZE = 10 # set to a higher value like 15
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 10
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500
SAVE_EVERY_STEPS = 1000  # 2500 takes too long about 20 minutes
LOG_EVERY_STEPS = 50

DRY_RUN = "--dry-run" in sys.argv
NO_RESUME = "--no-resume" in sys.argv
EPISODES = [0, 1, 2, 3] if DRY_RUN else None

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

def compute_action_prediction_loss(policy, batch):
    # Compute the action prediction loss for a given batch
    with torch.no_grad():
    # Generate predicted action chunk
        action_output = policy.select_action(batch)

        # Ground-truth actions
        target_actions = batch["action"]

        # Compare predictions and targets
        action_prediction_mse = torch.nn.functional.mse_loss(
            action_output,
            target_actions[:, 0],
        )

    return action_prediction_mse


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


def main():
    # Config and Device setup
    os.cpu_count()
    MODEL_ID = "HuggingFaceVLA/smolvla_libero"
    DATASET_ID = "lerobot/libero"  # Drop-in replacement dataset

    cpu_count = os.cpu_count() or 1
    workers = cpu_count // 2
    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load pretrained base policy
    print(f"Loading base policy: {MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID)

    # only use 10 action steps of the action chunk, chunk size is typically 50
    policy.config.n_action_steps = 10

    # Load LIBERO dataset
    meta_dataset = LeRobotDataset(DATASET_ID, episodes=EPISODES)
    delta_timestamps = build_delta_timestamps(policy.config, meta_dataset.fps)
    dataset = LeRobotDataset(
        DATASET_ID, episodes=EPISODES, delta_timestamps=delta_timestamps
    )

    # Build preprocessor/postprocessor
    preprocess, postprocess = make_pre_post_processors(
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
        pin_memory=True,
        drop_last=True,
    )

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0

    opt_step = 0

    # Checkpointing Code
    # if resume_dir is not None:
    #     pass

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0
    running_grad_norm=0.0

    print(f"Starting LoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)

    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        # iterate over batches of robot demonstrations
        for raw_batch in dataloader:

            # Used for basic inference
            # additionally used for comparing action chunk vs ground truth actions
            batch = preprocess(raw_batch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                flow_matching_loss, _ = policy.forward(batch)
                scaled_loss = flow_matching_loss / GRAD_ACCUM_STEPS

            # backprpopagate
            scaled_loss.backward()
            running_loss += flow_matching_loss.item()

            # store various losses
            if micro_step % GRAD_ACCUM_STEPS == 0:

                # Grad_norm
                # Clip gradients and capture the total norm BEFORE clipping.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    max_norm=1.0
                )
                running_grad_norm += grad_norm.item()



                # clip the gradient
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % LOG_EVERY_STEPS == 0:
                    # store the current learning rate
                    current_lr = scheduler.get_last_lr()[0]
                    avg_loss = running_loss / (LOG_EVERY_STEPS * GRAD_ACCUM_STEPS)
                    vram_gb = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)
                    print(
                        f"Step {opt_step}/{MAX_STEPS} | "
                        f"Flow-Matching Loss: {avg_loss:.4f} | "
                        f"Running Loss: {running_loss:.4f} | "
                        f"LR: {current_lr:.2e} | "
                        f"Gradient Norm: {grad_norm:.2f} GB",
                        f"Peak VRAM: {vram_gb:.2f} GB",
                        flush=True,
                    )
                    running_loss = 0.0
                """
                    Compare gt with actions taken
                    we only compare flow matching expert
                    we pause executino and run inference on a batch once in a while
                """

                # TODO: aggregate these states in a graph and save to disk
                if opt_step % 250 == 0:
                    action_mse, action_mae = compute_action_metrics(
                        policy,
                        batch
                    )

                    print(
                        f"Action MSE: {action_mse:.6f} | "
                        f"Action MAE: {action_mae:.6f}"
                    )

            if opt_step >= MAX_STEPS:
                break

if __name__ == "__main__":
    main()
