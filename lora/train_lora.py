import math
import os
import sys
import warnings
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

BATCH_SIZE = 16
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


def dry_run():
    # Config and Device setup
    os.cpu_count()
    MODEL_ID = "HuggingFaceVLA/smolvla_libero"
    DATASET_ID = "lerobot/libero"  # Drop-in replacement dataset
    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    BATCH_SIZE = 8
    print(f"Using device: {DEVICE}")

    # Policy
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(DEVICE)

    # LORA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
    )

    policy.model.vlm_with_expert = get_peft_model(
        policy.model.vlm_with_expert, lora_config
    )
    policy.eval()

    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in policy.parameters())
    print(
        f"Trainable params: {trainable_params:,} | Total params: {total_params:,} | Trainable%: {100 * trainable_params / total_params:.4f}%"
    )

    # Load Dataset and Preprocessors
    dataset = LeRobotDataset(DATASET_ID)
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )
    # Create Dataloader

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Batch Inference loop

    # Dynamic Camera/State Key mapping (Note: needed to Ensure dataset keys match what SmolVLA expects in input_features) for Batches

    policy_input_keys = list(policy.config.input_features.keys())

    NUMBER_OF_BATCHES_TO_ITERATE = 5
    mean_squared_error_losses = []
    l1_losses = []
    for step, batch in enumerate(dataloader):
        # Move tensor features in batch to target device
        device_batch = {}
        for key, val in batch.items():
            if isinstance(val, torch.Tensor):
                device_batch[key] = val.to(DEVICE)
            else:
                device_batch[key] = val

        # Dynamic Key Remapping for SmolVLA
        processed_batch = {}
        for key, tensor in device_batch.items():
            if key in policy_input_keys:
                processed_batch[key] = tensor
            elif "images" in key:
                expected_img_keys = [k for k in policy_input_keys if "images" in k]
                if expected_img_keys:
                    processed_batch[expected_img_keys[0]] = tensor

        # Inject batch of language task prompts if missing
        current_batch_size = next(iter(processed_batch.values())).shape[0]
        if (
            "task" not in processed_batch
            and "observation.language.tokens" not in processed_batch
        ):
            processed_batch["task"] = ["pick up the target object"] * current_batch_size
        # Preprocessing and Model Inference
        input_batch = preprocess(processed_batch)
        with torch.inference_mode():
            raw_actions = policy.select_action(input_batch)
            final_actions = postprocess(raw_actions)

        print(
            f"Batch {step + 1} | Input Batch Size: {current_batch_size} | Action Output Shape: {final_actions.shape}"
        )

        # Accumulate Statistics Across the dataset
        # Ground-truth actions from the dataset
        ground_truth_actions = batch.get("action")
        if ground_truth_actions is not None:
            ground_truth = ground_truth_actions.to(final_actions.device).float()
            # Align shapes if select_action returns a chunk:
            # final_actions is often (B, chunk, A); gt is (B, A).
            # Use only the first predicted action, or slice gt to match.
            if final_actions.ndim == 3:
                pred = final_actions[:, 0, :]  # first step of chunk
                ground_truth = ground_truth[:, : pred.shape[-1]]  # match action dim
            else:
                pred = final_actions
                ground_truth = ground_truth[:, : pred.shape[-1]]

            mean_squared_error = torch.mean((pred - ground_truth) ** 2).item()
            l1_loss = torch.mean(torch.abs(pred - ground_truth)).item()
            mean_squared_error_losses.append(mean_squared_error)
            l1_losses.append(l1_loss)

        print(
            f"Batch {step + 1} | MSE: {mean_squared_error:.5f} | L1: {l1_loss:.5f} "
            f"| running MSE: {np.mean(mean_squared_error):.5f}"
        )

        """
        !!!!!!!!!!!!!!!!!!!!!!!!!WARNING!!!!!!!!!!!!!!!!!!!!!!!!!
        PLEASE COMMENT THIS LINE TO RUN THROUHGH THE ENTIRE DATASET.
        NUMBER_OF_BATCHES_TO_ITERATE is set to a limited number for demo purposes.
        """
        if step >= (NUMBER_OF_BATCHES_TO_ITERATE - 1):
            break

    # Inference Statistics
    print("\n--- Inference Successful ---")
    print(f"\nOffline metrics over {len(mean_squared_error_losses)} batches:")
    print(f"  Mean Squared Error Loss: {np.mean(mean_squared_error_losses):.5f}")
    print(f"  Mean Absolute Error Loss : {np.mean(l1_losses):.5f}")


def build_delta_timestamps(policy_cfg, fps: float):
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        chunk_size = getattr(policy_cfg, "n_action_steps", 50)
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


def main():
    # Config and Device setup
    os.cpu_count()
    MODEL_ID = "HuggingFaceVLA/smolvla_libero"
    DATASET_ID = "lerobot/libero"  # Drop-in replacement dataset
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
    policy.config.n_action_steps = 10

    # Load LIBERO dataset
    meta_dataset = LeRobotDataset(DATASET_ID, episodes=EPISODES)
    delta_timestamps = build_delta_timestamps(policy.config, meta_dataset.fps)
    dataset = LeRobotDataset(
        DATASET_ID, episodes=EPISODES, delta_timestamps=delta_timestamps
    )

    # Build preprocessor/postprocessor
    preprocess, _postprocess = make_pre_post_processors(
        policy.config,
        BASE_MODEL_ID,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    # lora_config = LoraConfig(
    #     r=16,
    #     lora_alpha=32,
    #     target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    #     lora_dropout=0.05,
    #     bias="none",
    # )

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
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, MAX_STEPS - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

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

    opt_step = 0

    # Checkpointing Code
    # if resume_dir is not None:
    #     pass

    policy.train()
    optimizer.zero_grad()
    micro_step = 0
    running_loss = 0.0

    print(f"Starting LoRA training from step {opt_step} to {MAX_STEPS}...", flush=True)

    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        for raw_batch in dataloader:
            batch = preprocess(raw_batch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # TODO: Keep track of this loss
                loss, _ = policy.forward(batch)
                scaled_loss = loss / GRAD_ACCUM_STEPS

            scaled_loss.backward()
            running_loss += loss.item()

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

                print(
                    f"Step {opt_step}/{MAX_STEPS} | "
                    f"Flow-Matching Loss: {avg_loss:.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e} | ",
                    flush=True
                )


            if opt_step >= MAX_STEPS:
                break


if __name__ == "__main__":
    main()
