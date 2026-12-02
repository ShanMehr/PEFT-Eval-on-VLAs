import math
import shutil
import signal
import sys
from pathlib import Path

import bitsandbytes as bnb
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from torch.utils.data import DataLoader

BASE_MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("./outputs/smolvla_qlora_libero_train")

BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 10_000
LEARNING_RATE = 1e-4
WARMUP_STEPS = 500
SAVE_EVERY_STEPS = 1000  # 2500 takes too long about 20 minutes
LOG_EVERY_STEPS = 50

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

    print(f"Saved QLoRA checkpoint to {save_dir} (step {opt_step})", flush=True)


def main():
    assert torch.cuda.is_available(), "QLoRA training requires a CUDA GPU."
    register_signal_handlers()
    DEVICE = torch.device("cuda")
    device = DEVICE
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # resume from latest from output_{step_count}
    resume_dir = None if NO_RESUME else find_latest_checkpoint(OUTPUT_DIR)
    if resume_dir is not None:
        print(f"Found checkpoint to recover: {resume_dir}", flush=True)

    # Load pretrained base policy
    print(f"Loading base policy: {BASE_MODEL_ID}", flush=True)
    policy = SmolVLAPolicy.from_pretrained(BASE_MODEL_ID)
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
        BASE_MODEL_ID,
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

    policy.to(device)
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
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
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


if __name__ == "__main__":
    main()
