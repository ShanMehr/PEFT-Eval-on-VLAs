import inspect
import json
import os
import signal
import types
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .lora_sp_module import LoraMSPConfig, LoraMSPLinear, apply_lora_sp

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("outputs/smolvla_phase_lora_libero")
CKPT_PATH = OUTPUT_DIR / "checkpoint_final.pt"
BEST_CKPT_PATH = OUTPUT_DIR / "checkpoint_best.pt"
BATCH_SIZE = 3
MAX_STEPS = 12000
LEARNING_RATE = 1e-4
SPLIT_SEED = 43
VAL_EVERY_STEPS = 250
SAVE_EVERY_STEPS = 250
LOG_EVERY_STEPS = 20
NUM_WORKERS = 2  # safe default for local and HPC runs
VAL_BATCH_SIZE = 16
RANK = 16
GRAD_ACCUMULATED_STEPS = 2

_STOP_REQUESTED = False

"""
Code Adapted from: PhaseLoRA: Control-Regime-Conditioned Low-Rank Adaptation for Continuous-Action Vision-Language-Action Policies
@misc{guo2026phaseloracontrolregimeconditionedlowrankadaptation,
      title={PhaseLoRA: Control-Regime-Conditioned Low-Rank Adaptation for Continuous-Action Vision-Language-Action Policies},
      author={Yufei Guo and Yinan Wu and Haoran Duan and Guiguang Ding and Jungong Han},
      year={2026},
      eprint={2608.15285},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2608.15285},
}
Source: https://github.com/Grinffin/PhaseLoRA
Directory: PhaseLoRA/src/openpi/models_pytorch/gemma_pytorch.py
"""

"""
Code Imported from: Adaptive Capacity Allocation for Vision Language Action Fine-tuning}
@misc{kim2026adaptivecapacityallocationvision,
      title={Adaptive Capacity Allocation for Vision Language Action Fine-tuning},
      author={Donghoon Kim and Minji Bae and Unghui Nam and Gyeonghun Kim and Suyun Lee and Kyuhong Shim and Byonghyo Shim},
      year={2026},
      eprint={2603.07404},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2603.07404},
}
Source: https://github.com/dhkim-furiosa/LoRA-SP
Directory: PhaseLoRA/src/openpi/models_pytorch/gemma_pytorch.py
"""


# Lora SP Configuration
LORA_SP_R = 16
LORA_SP_ALPHA = 32
LORA_SP_NUM_EXPERTS = 16
LORA_SP_TARGET_THRESHOLD = 0.9


""" JET Lora SP Reference Code """


"""
lets save this for later
TODO:
"""
# def save_lora_sp_checkpoint(
#     raw_policy: SmolVLAPolicy,
#     preprocess,
#     postprocess,
#     save_dir: Path,
#     optimizer: torch.optim.Optimizer | None = None,
#     scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
#     opt_step: int = 0,
#     rank: int = 0,
#     is_distributed: bool = False,
# ):
#     if is_main_process(rank):
#         tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
#         if tmp_dir.exists():
#             shutil.rmtree(tmp_dir)
#         tmp_dir.mkdir(parents=True, exist_ok=True)

#         trainable_names = {
#             name for name, param in raw_policy.named_parameters() if param.requires_grad
#         }
#         trainable_state = {
#             k: v.detach().cpu()
#             for k, v in raw_policy.state_dict().items()
#             if k in trainable_names
#         }
#         torch.save(trainable_state, tmp_dir / "trainable_state.pt")

#         raw_policy.config.save_pretrained(tmp_dir)
#         preprocess.save_pretrained(tmp_dir)
#         postprocess.save_pretrained(tmp_dir)

#         if optimizer is not None and scheduler is not None:
#             training_state = {
#                 "opt_step": opt_step,
#                 "optimizer": optimizer.state_dict(),
#                 "scheduler": scheduler.state_dict(),
#                 "cpu_rng_state": torch.get_rng_state(),
#                 "cuda_rng_state": (
#                     torch.cuda.get_rng_state() if torch.cuda.is_available() else None
#                 ),
#             }
#             torch.save(training_state, tmp_dir / "training_state.pt")

#         if save_dir.exists():
#             shutil.rmtree(save_dir)
#         tmp_dir.rename(save_dir)
#         print(f"Saved LoRA-SP checkpoint to {save_dir} (step {opt_step})", flush=True)

#     # only got 1
#     # ddp_barrier(is_distributed)


"""
    END OF LORASP
"""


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


def build_delta_timestamps(policy_cfg, fps, expected_steps):
    return {"action": [i / fps for i in range(-expected_steps, policy_cfg.chunk_size)]}


class PhaseLoRARouting:
    """
    Broadcasts route_pe, to all PERoutedLoRALinear layers without altering transformer forward().
    route_pe is a (B=batch_size, 2) shared tensor of (P, E) routing coefficients in range [0, 1] that is propagated to action expert layers.
    P: event phase progress in range [0.0=start, 1.0=end]
    B: event phase indicator in range[0.0=inactive, 1.0=active]
    """

    enabled: bool = True
    route_pe: Tensor | None = None

    @classmethod
    @contextmanager
    def routing(cls, route_pe: Tensor | None):
        prev = cls.route_pe
        cls.route_pe = route_pe
        try:
            yield
            # yield to context to await completion of other processses
        finally:
            cls.route_pe = prev


@dataclass
class PhaseLoRAConfig:
    rank: int = 16
    alpha: float = 16.0
    # TODO: consider only targetting attention
    attn_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_targets: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
    # Embodiment adaptation and inference replanning
    n_action_steps: int | None = 5
    # Router settings

    # Router parameters
    action_dim: int = 7
    gripper_indices: tuple[int, ...] = (6,)
    router_hidden_dim: int = 128
    history_steps: int = 6  # number of action chunks to retain
    chunk_prefix_steps: int = 5
    router_dropout: float = 0.1
    # Weak supervision settings
    p_loss_weight: float = 0.2
    e_loss_weight: float = 0.2
    p_huber_delta: float = 0.1
    gripper_change_thresh: float = 0.25
    fine_motion_thresh: float = 0.05


class PERoutedLoRALinear(nn.Module):
    """Single-bank PhaseLoRA: DeltaW(P, E) = (B0 + P*B_p + E*B_e + P*E*B_pe) A."""

    # TODO: Switch to Multibank PhaseLora, different Lora for different phases
    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        alpha: float,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")

        # The layer to be wrapped and adapted by PhaseLoRA
        self.base_linear = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        for param in self.base_linear.parameters():
            param.requires_grad = False

        # Keep LoRA weights in float32 to prevent optimizer underflow when base weights are bfloat16
        device = base_linear.weight.device
        lora_dtype = torch.float32

        """
            Base Lora: W=BA

            Four Matrices in Phase LoRA:
            B0: Base LoRA matrix (B0) for all phases
            BPp: LoRA matrix for phase P (BPp)
            EBe: LoRA matrix for phase E (EBe)
            PEBpe: LoRA matrix that depends on P and E (PEBpe)
            PhaseLora= W=(B0+BPp+EBe+PEBpe)A

        """

        # DeltaW(P, E) = (B0 + P*B_p + E*B_e + P*E*B_pe) A
        self.lora_a = nn.Linear(
            base_linear.in_features, rank, bias=False, device=device, dtype=lora_dtype
        )
        self.lora_b_base = nn.Linear(
            rank, base_linear.out_features, bias=False, device=device, dtype=lora_dtype
        )
        self.lora_b_p = nn.Linear(
            rank, base_linear.out_features, bias=False, device=device, dtype=lora_dtype
        )
        self.lora_b_e = nn.Linear(
            rank, base_linear.out_features, bias=False, device=device, dtype=lora_dtype
        )
        self.lora_b_pe = nn.Linear(
            rank, base_linear.out_features, bias=False, device=device, dtype=lora_dtype
        )

        # Init the A and 4 lora B matrices
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.lora_b_base.weight)
        nn.init.zeros_(self.lora_b_p.weight)
        nn.init.zeros_(self.lora_b_e.weight)
        nn.init.zeros_(self.lora_b_pe.weight)

    def _resolve_route_pe(self, x: Tensor, dtype: torch.dtype) -> Tensor:
        """
        Resolve the route_pe tensor for the current forward pass.
        If PhaseLoRARouting.route_pe is set, use it directly.
        If not, compute it from the input tensor x.
        Used to grab the propagated P, E routing coefficients from the context manager.
        """
        route_pe = PhaseLoRARouting.route_pe

        if route_pe is None:
            # on the first layer preceding gru we need to compute the route_pe from the input tensor x
            route_pe = torch.full(
                (x.shape[0], 2), 0.5, device=x.device, dtype=torch.float32
            )
        else:
            route_pe = route_pe.to(device=x.device, dtype=torch.float32)

        if route_pe.ndim == 1:
            route_pe = route_pe.unsqueeze(0)
        if route_pe.shape[0] == 1 and x.shape[0] > 1:
            route_pe = route_pe.expand(x.shape[0], -1)
        if route_pe.shape[0] != x.shape[0] or route_pe.shape[-1] != 2:
            raise ValueError(
                f"Expected route_pe shape ({x.shape[0]}, 2), got {tuple(route_pe.shape)}"
            )
        # range of P, E is [0.0, 1.0], so we clamp to that range
        return route_pe.clamp(0.0, 1.0).to(dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        W_base_matrix = self.base_linear(x)
        if not PhaseLoRARouting.enabled:
            return W_base_matrix

        lora_dtype = self.lora_a.weight.dtype
        route_pe = self._resolve_route_pe(x, lora_dtype)
        # get the previous route
        p, e = route_pe[:, 0], route_pe[:, 1]
        c_bp, c_be, c_bpe = (p, e, p * e)

        a_out = self.lora_a(x.to(dtype=lora_dtype))
        b_lora = self.lora_b_base(a_out)

        # we need to reshape the c_bp, c_be, c_bpe to match the shape for matmul
        while c_bp.ndim < b_lora.ndim:
            c_bp = c_bp.unsqueeze(-1)
            c_be = c_be.unsqueeze(-1)
            c_bpe = c_bpe.unsqueeze(-1)

        # DeltaW(P, E) = (B0 + P*B_p + E*B_e + P*E*B_pe) A
        lora = (
            b_lora
            + c_bp * self.lora_b_p(a_out)
            + c_be * self.lora_b_e(a_out)
            + c_bpe * self.lora_b_pe(a_out)
        )
        return W_base_matrix + (lora * self.scaling).to(dtype=W_base_matrix.dtype)

    @property
    def weight(self):
        return self.base_linear.weight

    @property
    def bias(self):
        return self.base_linear.bias


class PhaseLoRARouter(nn.Module):
    def __init__(self, prefix_dim: int, state_dim: int, cfg: PhaseLoRAConfig):
        super().__init__()
        self.cfg = cfg
        self.expected_steps = cfg.history_steps * cfg.chunk_prefix_steps
        action_feat_dim = 3 * cfg.action_dim + 2 * len(cfg.gripper_indices)

        # visiona & language representation
        self.prefix_proj = nn.Linear(prefix_dim, cfg.router_hidden_dim)

        # robotic join arms & preprioception states
        self.state_proj = nn.Linear(state_dim, cfg.router_hidden_dim)

        # recent robotic actions
        self.action_proj = nn.Linear(action_feat_dim, cfg.router_hidden_dim)

        # define a GRU based RNN router to process the concatenated prefix, state, and action history features
        # outputs a single routing probability for each of the two routing coefficients (P, E)
        # TODO: mammba/mamba2 layer? makes harder to train...
        # The paper says to leave it as is and gets trained during training time
        self.gru = nn.GRU(
            input_size=cfg.router_hidden_dim,
            hidden_size=cfg.router_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.p_head = nn.Linear(cfg.router_hidden_dim, 1)
        self.e_head = nn.Linear(cfg.router_hidden_dim, 1)

        # Per-batch contiguous rolling history buffer: (B, expected_steps, action_dim)
        self._infer_action_history: Tensor | None = None

    def forward(
        self,
        prefix_embs: Tensor,
        prefix_pad_masks: Tensor,
        state: Tensor,
        router_action_history: Tensor | None = None,
    ) -> Tensor:
        route_pe, _ = self.forward_with_logits(
            prefix_embs=prefix_embs,
            prefix_pad_masks=prefix_pad_masks,
            state=state,
            router_action_history=router_action_history,
        )
        return route_pe

    def forward_with_logits(
        self,
        prefix_embs: Tensor,
        prefix_pad_masks: Tensor,
        state: Tensor,
        router_action_history: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        B = state.shape[0]
        device = state.device
        dtype = self.prefix_proj.weight.dtype

        mask = prefix_pad_masks.to(dtype=prefix_embs.dtype)
        prefix_pool = (prefix_embs * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        prefix_pool = prefix_pool.to(dtype=dtype)

        state_dim = self.state_proj.in_features
        state_feat = state.to(dtype=dtype)
        if state_feat.shape[-1] < state_dim:
            pad = torch.zeros(
                B, state_dim - state_feat.shape[-1], device=device, dtype=dtype
            )
            state_feat = torch.cat([state_feat, pad], dim=-1)
        else:
            state_feat = state_feat[:, :state_dim]

        if router_action_history is not None:
            seq = router_action_history.to(device=device, dtype=dtype)
            if seq.ndim == 4:
                seq = seq.reshape(B, -1, seq.shape[-1])
            seq = seq[:, -self.expected_steps :, : self.cfg.action_dim]
            if seq.shape[1] < self.expected_steps:
                pad = torch.zeros(
                    B,
                    self.expected_steps - seq.shape[1],
                    self.cfg.action_dim,
                    device=device,
                    dtype=dtype,
                )
                seq = torch.cat([pad, seq], dim=1)
        elif not self.training:
            seq = self._get_inference_action_seq(B, device=device, dtype=dtype)
        else:
            seq = torch.zeros(
                B, self.expected_steps, self.cfg.action_dim, device=device, dtype=dtype
            )

        action_hidden = self.action_proj(self._build_temporal_features(seq))
        cond_hidden = F.silu(
            self.prefix_proj(prefix_pool) + self.state_proj(state_feat)
        ).unsqueeze(1)
        router_in = action_hidden + cond_hidden
        if self.cfg.router_dropout > 0.0 and self.training:
            router_in = F.dropout(router_in, p=self.cfg.router_dropout, training=True)

        gru_out, _ = self.gru(router_in)
        last_hidden = gru_out[:, -1]
        p_logit = self.p_head(last_hidden).squeeze(-1).to(torch.float32)
        e_logit = self.e_head(last_hidden).squeeze(-1).to(torch.float32)

        route_pe = torch.stack([torch.sigmoid(p_logit), torch.sigmoid(e_logit)], dim=-1)
        return route_pe, e_logit

    def reset(self) -> None:
        """
        Reset the internal action history buffer for a new episode.
        """
        self._infer_action_history = None

    def _build_temporal_features(self, action_seq: Tensor) -> Tensor:
        diff = torch.zeros_like(action_seq)
        if action_seq.shape[1] > 1:
            # at = [∆xt, ∆yt, ∆zt, ∆rxt , ∆ryt , ∆rzt , gt] ∈ [−1, 1]7
            diff[:, 1:, :] = action_seq[:, 1:, :] - action_seq[:, :-1, :]

        # compute the jerk (change in acceleration) for the action sequence
        # jerk = action -2 * action[t-1] + action[t-2]
        jerk = torch.zeros_like(action_seq)
        if action_seq.shape[1] > 2:
            jerk[:, 2:, :] = diff[:, 2:, :] - diff[:, 1:-1, :]

        gripper = action_seq[:, :, self.cfg.gripper_indices]
        gripper_change = torch.abs(diff[:, :, self.cfg.gripper_indices])
        return torch.cat([action_seq, diff, jerk, gripper, gripper_change], dim=-1)

    def _get_inference_action_seq(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """
        Gets the recent action history
        """
        if (
            self._infer_action_history is None
            or self._infer_action_history.shape[0] != batch_size
        ):
            return torch.zeros(
                batch_size,
                self.expected_steps,
                self.cfg.action_dim,
                device=device,
                dtype=dtype,
            )
        return self._infer_action_history.to(device=device, dtype=dtype)

    def append_executed_actions(self, actions: Tensor) -> None:
        """Append 1 or more contiguous executed action steps per batch element.

        Accepts shape (D,), (B, D), or (B, T, D) in normalized action space.
        """

        # take actions out of gpu
        # normalize the action sequence to have correct dimension, pad if needed
        chunk = actions.detach().to(device="cpu", dtype=torch.float32)
        if chunk.ndim == 1:
            chunk = chunk.view(1, 1, -1)
        elif chunk.ndim == 2:
            chunk = chunk.unsqueeze(1)
        elif chunk.ndim != 3:
            raise ValueError(
                f"Expected 1D/2D/3D actions, got shape {tuple(chunk.shape)}"
            )

        B, T, D = chunk.shape
        if T == 0:
            return

        if D < self.cfg.action_dim:
            pad = torch.zeros(B, T, self.cfg.action_dim - D, dtype=torch.float32)
            chunk = torch.cat([chunk, pad], dim=-1)
        else:
            chunk = chunk[:, :, : self.cfg.action_dim]

        if (
            self._infer_action_history is None
            or self._infer_action_history.shape[0] != B
        ):
            self._infer_action_history = torch.zeros(
                B, self.expected_steps, self.cfg.action_dim, dtype=torch.float32
            )

        if T >= self.expected_steps:
            self._infer_action_history = chunk[:, -self.expected_steps :, :].clone()
        else:
            self._infer_action_history = torch.cat(
                [self._infer_action_history[:, T:, :], chunk], dim=1
            )

    def compute_supervision_loss(
        self,
        route_pe: Tensor,
        target_p: Tensor | None = None,
        target_e: Tensor | None = None,
        e_logit: Tensor | None = None,
    ) -> Tensor:
        loss = route_pe.new_tensor(0.0, dtype=torch.float32)
        if target_p is not None and self.cfg.p_loss_weight > 0.0:
            p_pred = route_pe[:, 0].to(torch.float32)
            t_p = (
                target_p.detach()
                .to(device=route_pe.device, dtype=torch.float32)
                .reshape(-1)
                .clamp(0.0, 1.0)
            )
            loss = loss + self.cfg.p_loss_weight * F.huber_loss(
                p_pred, t_p, delta=self.cfg.p_huber_delta
            )
        if target_e is not None and self.cfg.e_loss_weight > 0.0:
            t_e = (
                target_e.detach()
                .to(device=route_pe.device, dtype=torch.float32)
                .reshape(-1)
                .clamp(0.0, 1.0)
            )
            if e_logit is None:
                e_logit = torch.logit(
                    route_pe[:, 1].to(torch.float32).clamp(1e-6, 1.0 - 1e-6)
                )
            else:
                e_logit = e_logit.to(
                    device=route_pe.device, dtype=torch.float32
                ).reshape(-1)
            loss = loss + self.cfg.e_loss_weight * F.binary_cross_entropy_with_logits(
                e_logit, t_e
            )
        return loss


def inject_phase_lora_into_expert(lm_expert: nn.Module, cfg: PhaseLoRAConfig) -> int:
    """Wrap target nn.Linear layers in SmolVLA's lm_expert with PERoutedLoRALinear."""
    replaced = 0
    for layer in lm_expert.layers:
        for name in cfg.attn_targets:
            if hasattr(layer.self_attn, name):
                linear = getattr(layer.self_attn, name)
                if isinstance(linear, nn.Linear):
                    setattr(
                        layer.self_attn,
                        name,
                        PERoutedLoRALinear(
                            linear,
                            rank=cfg.rank,
                            alpha=cfg.alpha,
                        ),
                    )
                    replaced += 1
        for name in cfg.mlp_targets:
            if hasattr(layer.mlp, name):
                linear = getattr(layer.mlp, name)
                if isinstance(linear, nn.Linear):
                    setattr(
                        layer.mlp,
                        name,
                        PERoutedLoRALinear(
                            linear,
                            rank=cfg.rank,
                            alpha=cfg.alpha,
                        ),
                    )
                    replaced += 1
    return replaced


def apply_phase_lora(policy: nn.Module, cfg: PhaseLoRAConfig) -> int:
    """Attach PhaseLoRA to a loaded Policy"""
    if getattr(policy, "_phase_lora_applied", False):
        return 0

    model = policy.model

    # 1. Freeze base model
    for p in policy.parameters():
        p.requires_grad = False

    # Configure replanning horizon for responsive phase switching at inference
    if cfg.n_action_steps is not None:
        policy.config.n_action_steps = cfg.n_action_steps
        if model.config is not policy.config:
            model.config.n_action_steps = cfg.n_action_steps

    # 4. Wrap lm_expert linear layers and ensure gradient checkpointing is off
    lm_expert = model.vlm_with_expert.lm_expert
    # Print layers of expert:
    # for i, layer in enumerate(lm_expert.layers):
    #     print(f"Layer {i}: {layer}")

    if hasattr(lm_expert, "gradient_checkpointing"):
        lm_expert.gradient_checkpointing = False
    replaced = inject_phase_lora_into_expert(lm_expert, cfg)
    if replaced == 0:
        raise RuntimeError("No expert linear layers were wrapped")

    # 5. Attach router to policy.model so it is tracked by parameters() and state_dict()
    ref_param = next(lm_expert.parameters())
    vlm_hidden_size = model.vlm_with_expert.config.text_config.hidden_size
    model.phase_router = PhaseLoRARouter(
        prefix_dim=vlm_hidden_size,
        state_dim=model.config.max_state_dim,
        cfg=cfg,
    ).to(device=ref_param.device, dtype=torch.float32)

    ctx: dict[str, object] = {}

    orig_policy_forward = policy.forward
    orig_select_action = policy.select_action
    orig_embed_prefix = model.embed_prefix
    orig_forward = model.forward
    orig_sample_actions = model.sample_actions
    orig_reset = policy.reset

    fwd_sig = inspect.signature(orig_forward)
    sample_sig = inspect.signature(orig_sample_actions)

    def wrapped_policy_forward(self, batch, *args, **kwargs):
        batch = dict(batch)
        ctx["router_action_history"] = batch.pop("router_action_history", None)
        route_label_p = batch.pop("route_label_p", None)
        route_label_e = batch.pop("route_label_e", None)
        ctx.pop("route_pe", None)
        ctx.pop("route_e_logit", None)

        try:
            loss, loss_dict = orig_policy_forward(batch, *args, **kwargs)
            loss_dict["flow_matching_loss"] = float(loss.detach().item())
            route_pe = ctx.get("route_pe")
            if route_pe is None:
                raise RuntimeError("PhaseLoRA router was not invoked")
            route_e_logit = ctx.get("route_e_logit")
            if route_pe is not None:
                router_loss = self.model.phase_router.compute_supervision_loss(
                    route_pe,
                    target_p=route_label_p,
                    target_e=route_label_e,
                    e_logit=route_e_logit,
                )
                loss = loss + router_loss
                loss_dict["router_loss"] = float(router_loss.detach().item())
                loss_dict["route_p_mean"] = float(route_pe[:, 0].detach().mean().item())
                loss_dict["route_e_mean"] = float(route_pe[:, 1].detach().mean().item())
            return loss, loss_dict
        finally:
            ctx.clear()

    def wrapped_embed_prefix(self, *args, **kwargs):
        prefix_embs, prefix_pad_masks, prefix_att_masks = orig_embed_prefix(
            *args, **kwargs
        )
        if "state" in ctx:
            route_pe, e_logit = self.phase_router.forward_with_logits(
                prefix_embs=prefix_embs,
                prefix_pad_masks=prefix_pad_masks,
                state=ctx["state"],
                router_action_history=ctx.get("router_action_history"),
            )
            ctx["route_pe"] = route_pe
            ctx["route_e_logit"] = e_logit
            PhaseLoRARouting.route_pe = route_pe
        return prefix_embs, prefix_pad_masks, prefix_att_masks

    def wrapped_forward(self, *args, **kwargs):
        if self.training and getattr(
            self.vlm_with_expert.lm_expert, "gradient_checkpointing", False
        ):
            raise RuntimeError(
                "Gradient checkpointing on lm_expert is incompatible with "
                "context-managed PhaseLoRARouting (backward recomputation would lose route_pe). "
                "Keep lm_expert.gradient_checkpointing = False."
            )

        router_action_history = kwargs.pop(
            "router_action_history", ctx.get("router_action_history")
        )
        kwargs.pop("route_label_p", None)
        kwargs.pop("route_label_e", None)

        bound = fwd_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        prev_state = ctx.get("state")
        prev_hist = ctx.get("router_action_history")
        ctx["state"] = bound.arguments["state"]
        ctx["router_action_history"] = router_action_history

        with PhaseLoRARouting.routing(None):
            try:
                return orig_forward(*args, **kwargs)
            finally:
                if prev_state is None:
                    ctx.pop("state", None)
                else:
                    ctx["state"] = prev_state
                if prev_hist is None:
                    ctx.pop("router_action_history", None)
                else:
                    ctx["router_action_history"] = prev_hist

    def wrapped_select_action(self, batch, *args, **kwargs):
        prev_in_select = ctx.get("in_select_action", False)
        ctx["in_select_action"] = True
        try:
            action = orig_select_action(batch, *args, **kwargs)
            self.model.phase_router.append_executed_actions(action)
            return action
        finally:
            ctx["in_select_action"] = prev_in_select

    def wrapped_sample_actions(self, *args, **kwargs):
        bound = sample_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        prev_state = ctx.get("state")
        ctx["state"] = bound.arguments["state"]

        with PhaseLoRARouting.routing(None):
            try:
                actions = orig_sample_actions(*args, **kwargs)
                if not ctx.get("in_select_action", False):
                    exec_steps = getattr(
                        self.config, "n_action_steps", actions.shape[1]
                    )
                    self.phase_router.append_executed_actions(
                        actions[:, :exec_steps, :]
                    )
                return actions
            finally:
                if prev_state is None:
                    ctx.pop("state", None)
                else:
                    ctx["state"] = prev_state

    def wrapped_reset(self):
        orig_reset()
        self.model.phase_router.reset()

    policy.forward = types.MethodType(wrapped_policy_forward, policy)
    policy.select_action = types.MethodType(wrapped_select_action, policy)
    model.embed_prefix = types.MethodType(wrapped_embed_prefix, model)
    model.forward = types.MethodType(wrapped_forward, model)
    model.sample_actions = types.MethodType(wrapped_sample_actions, model)
    policy.reset = types.MethodType(wrapped_reset, policy)
    policy._phase_lora_applied = True

    return replaced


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


def build_episode_lengths(meta: LeRobotDatasetMetadata) -> dict[int, int]:
    """Extract {episode_index: length} across both LeRobot v2.1 (dict) and v3.0 (HF Dataset)."""
    episodes = meta.episodes
    if isinstance(episodes, dict):
        return {int(ep_idx): int(info["length"]) for ep_idx, info in episodes.items()}
    if hasattr(episodes, "column_names") and "length" in episodes.column_names:
        ep_indices = (
            episodes["episode_index"]
            if "episode_index" in episodes.column_names
            else range(len(episodes))
        )
        return {
            int(ep_idx): int(length)
            for ep_idx, length in zip(ep_indices, episodes["length"], strict=True)
        }
    return {i: int(row["length"]) for i, row in enumerate(episodes)}


def compute_weak_supervision_labels(
    batch: dict[str, Tensor],
    episode_lengths: dict[int, int],
    expected_steps: int,
    cfg: PhaseLoRAConfig,
) -> tuple[Tensor, Tensor]:
    """Compute weak supervision targets (P, E) from raw unnormalized LeRobotDataset batches.

    - P (progress): frame_index / max(episode_length - 1, 1) in [0, 1].
    - E (effort/interaction): 1.0 when a gripper transition or fine low-velocity motion occurs
      in the local window around the current timestep, else 0.0.
    """
    raw_actions = batch["action"].to(
        dtype=torch.float32
    )  # (B, expected_steps + chunk_size, D)
    B, T, D = raw_actions.shape

    ep_ids = batch["episode_index"].reshape(-1).tolist()
    frame_ids = batch["frame_index"].reshape(-1).to(dtype=torch.float32)
    denom = torch.tensor(
        [max(episode_lengths[int(ep)] - 1, 1) for ep in ep_ids],
        dtype=torch.float32,
        device=frame_ids.device,
    )
    route_label_p = (frame_ids / denom).clamp(0.0, 1.0)

    # Local window around current step t = expected_steps
    w_start = max(0, expected_steps - cfg.chunk_prefix_steps)
    w_end = min(T, expected_steps + cfg.chunk_prefix_steps)
    win_actions = raw_actions[:, w_start:w_end, :]  # (B, W, D)

    if "action_is_pad" in batch:
        win_valid = ~batch["action_is_pad"][:, w_start:w_end].to(dtype=torch.bool)
    else:
        win_valid = torch.ones(
            (B, win_actions.shape[1]), dtype=torch.bool, device=raw_actions.device
        )

    # Gripper transition signal across consecutive valid frames
    pair_valid = win_valid[:, 1:] & win_valid[:, :-1]  # (B, W - 1)
    if win_actions.shape[1] > 1 and len(cfg.gripper_indices) > 0:
        grip_vals = win_actions[:, :, cfg.gripper_indices]
        grip_diff = torch.abs(grip_vals[:, 1:, :] - grip_vals[:, :-1, :]).amax(dim=-1)
        grip_diff = grip_diff.masked_fill(~pair_valid, 0.0)
        has_gripper_event = grip_diff.amax(dim=-1) > cfg.gripper_change_thresh
    else:
        has_gripper_event = torch.zeros(B, dtype=torch.bool, device=raw_actions.device)

    # Fine-manipulation / contact proxy (low arm delta magnitude in local window)
    arm_indices = [i for i in range(D) if i not in cfg.gripper_indices]
    if arm_indices:
        arm_mag = torch.linalg.vector_norm(win_actions[:, :, arm_indices], dim=-1)
        valid_f = win_valid.to(dtype=torch.float32)
        mean_arm_mag = (arm_mag * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(
            1.0
        )
        is_fine_motion = mean_arm_mag < cfg.fine_motion_thresh
    else:
        is_fine_motion = torch.zeros(B, dtype=torch.bool, device=raw_actions.device)

    route_label_e = (has_gripper_event | is_fine_motion).to(dtype=torch.float32)
    return route_label_p, route_label_e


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

        policy.model.phase_router.append_executed_actions(
            batch["router_action_history"]
        )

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


@dataclass
class Evaluation_Statistics:
    # Running Stats
    avg_loss: float = 0
    avg_action_mse: float = 0
    avg_action_mae: float = 0
    total_steps: int = 0
    action_metric_count: int = 0

    # time series stats
    action_mse_losses: list[float] = field(default_factory=list)
    action_mae_losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)
    flow_matching_losses: list[float] = field(default_factory=list)
    scaled_losses: list[float] = field(default_factory=list)
    avg_val_losses: list[float] = field(default_factory=list)
    task_losses: list[float] = field(default_factory=list)

    # lora-sp losses
    spec_losses: list[float] = field(default_factory=list)
    bal_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)

    # performance statistics
    peak_vram_gb: float = 0

    # phase-lora losses
    router_losses: list[float] = field(default_factory=list)
    total_losses: list[float] = field(default_factory=list)
    route_p_means: list[float] = field(default_factory=list)
    route_e_means: list[float] = field(default_factory=list)


def validate_smolvla(
    policy,
    episodes,
    validation_dataloader,
    validation_dataset_preprocessor,
    device_str: str,
    device: str,
    workers: int = 0,
    *,
    expected_steps: int,
) -> float:
    print("Validating Model", flush=True)
    DEVICE = torch.device(device=device_str)
    policy.to(DEVICE)
    was_training = policy.training
    policy.eval()

    total_loss = 0.0
    total_samples = 0
    try:
        with torch.inference_mode():
            for raw_batch in validation_dataloader:
                batch = validation_dataset_preprocessor(raw_batch)
                if "action_is_pad" in raw_batch:
                    batch["action_is_pad"] = raw_batch["action_is_pad"].to(
                        batch["action"].device, dtype=torch.bool
                    )
                if (
                    batch["action"].shape[1]
                    != expected_steps + policy.config.chunk_size
                ):
                    raise ValueError(
                        "Expected concatenated history and future action chunk"
                    )

                # Separate historical actions from future action targets
                router_action_history = batch["action"][:, :expected_steps, :]
                batch["action"] = batch["action"][:, expected_steps:, :]

                # Handle padding
                if "action_is_pad" in batch:
                    hist_pad = batch["action_is_pad"][:, :expected_steps]

                    router_action_history = router_action_history.masked_fill(
                        hist_pad.unsqueeze(-1), 0.0
                    )

                    batch["action_is_pad"] = batch["action_is_pad"][:, expected_steps:]

                batch["router_action_history"] = router_action_history
                amp_context = nullcontext()

                with amp_context:
                    loss, _ = policy.forward(batch)
                    # Weight batch loss by its number of samples
                    # Weight batch loss by its number of samples
                    batch_size = batch["action"].shape[0]

                    total_loss += loss.detach().float().item() * batch_size
                    total_samples += batch_size

    finally:
        policy.train(was_training)
    if not total_samples:
        raise RuntimeError("Empty validation dataset")
    avg_validation_loss = total_loss / total_samples

    return avg_validation_loss


def test_smolvla(
    policy: SmolVLAPolicy,
    episodes,
    num_workers,
    device_str,
    train_stats,
    expected_steps,
):
    meta = LeRobotDatasetMetadata(DATASET_ID)
    DEVICE = torch.device(device=device_str)
    test_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=episodes,
        delta_timestamps=build_delta_timestamps(
            policy.config,
            meta.fps,
            expected_steps,
        ),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    test_preprocessor, _postprocess = make_processors(policy, train_stats, DEVICE.type)

    test_stats = Evaluation_Statistics()

    total_loss = 0.0
    total_samples = 0

    total_mse = 0.0
    total_mae = 0.0

    policy.eval()

    # Switch to infreence mode and clear queus
    policy.eval()
    policy.reset()

    # we dont need gradients
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(test_dataloader):
            batch = test_preprocessor(raw_batch)
            if "action_is_pad" in raw_batch:
                batch["action_is_pad"] = raw_batch["action_is_pad"].to(
                    batch["action"].device, dtype=torch.bool
                )
            if batch["action"].shape[1] != expected_steps + policy.config.chunk_size:
                raise ValueError(
                    "Expected concatenated history and future action chunk"
                )
            # Separate historical actions from future action targets
            router_action_history = batch["action"][:, :expected_steps, :]
            batch["action"] = batch["action"][:, expected_steps:, :]

            # Handle padding
            if "action_is_pad" in batch:
                hist_pad = batch["action_is_pad"][:, :expected_steps]

                router_action_history = router_action_history.masked_fill(
                    hist_pad.unsqueeze(-1), 0.0
                )

                batch["action_is_pad"] = batch["action_is_pad"][:, expected_steps:]

            batch["router_action_history"] = router_action_history

            # Mixed precision for CUDA, null context for macos
            amp_context = nullcontext()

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

    if not total_samples:
        raise RuntimeError("Empty test dataset")
    test_stats.avg_loss = total_loss / total_samples
    test_stats.avg_action_mse = total_mse / total_samples
    test_stats.avg_action_mae = total_mae / total_samples
    test_stats.action_metric_count = len(test_stats.action_mse_losses)
    return test_stats


def dump_stats(train_stats: Evaluation_Statistics, test_stats: Evaluation_Statistics):
    """
    Dump the Training and Testing Statistic Classes to a JSON file for analytics
    Write append
    """
    if train_stats is not None:
        training_file = (
            "./outputs/training/phase_lora_train_evaluation_statistics.jsonl"
        )
        with open(training_file, "a") as f:
            json.dump(vars(test_stats), f)
            f.write("\n")
    if test_stats is not None:
        test_file = "./outputs/training/phase_lora_test_evaluation_statistics.jsonl"
        with open(test_file, "a") as f:
            json.dump(vars(test_stats), f)
            f.write("\n")


def save_phase_lora_checkpoint(
    policy: nn.Module,
    cfg: PhaseLoRAConfig,
    path: str | Path,
) -> None:
    """Save all trainable PhaseLoRA weights (adapters and router)."""
    trainable_keys = [
        name for name, param in policy.named_parameters() if param.requires_grad
    ]
    full_state = policy.state_dict()
    trainable_state = {k: full_state[k].detach().cpu() for k in trainable_keys}

    io_shapes = {
        "action": tuple(policy.config.output_features["action"].shape),
        "state": tuple(policy.config.input_features["observation.state"].shape),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(cfg),
            "io_shapes": io_shapes,
            "trainable_keys": trainable_keys,
            "state_dict": trainable_state,
        },
        path,
    )


def load_phase_lora_checkpoint(
    policy: nn.Module,
    path: str | Path,
    device: torch.device | None = None,
) -> PhaseLoRAConfig:
    """Restore feature shapes, inject PhaseLoRA if needed, and load all trained weights."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    raw_cfg = dict(ckpt["config"])
    for tuple_field in ("attn_targets", "mlp_targets", "gripper_indices"):
        if tuple_field in raw_cfg and isinstance(raw_cfg[tuple_field], list):
            raw_cfg[tuple_field] = tuple(raw_cfg[tuple_field])
    cfg = PhaseLoRAConfig(**raw_cfg)

    if (
        getattr(policy, "_phase_lora_applied", False)
        and policy.model.phase_router.cfg != cfg
    ):
        raise ValueError("Checkpoint PhaseLoRA config does not match injected policy")
    apply_phase_lora(policy, cfg)

    incompatible = policy.load_state_dict(ckpt["state_dict"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys in PhaseLoRA checkpoint: {incompatible.unexpected_keys}"
        )
    expected_keys = {
        name for name, param in policy.named_parameters() if param.requires_grad
    }
    missing_trained = expected_keys.intersection(incompatible.missing_keys)
    if missing_trained:
        raise RuntimeError(
            f"Missing trained PhaseLoRA keys when loading checkpoint: {sorted(missing_trained)}"
        )

    if device is not None:
        policy.to(device)
    return cfg


def make_processors(policy, train_stats, device_str):
    # Explicitly override saved normalization buffers for pretrained pipelines.
    return make_pre_post_processors(
        policy.config,
        MODEL_ID,
        dataset_stats=train_stats,
        preprocessor_overrides={
            "device_processor": {"device": device_str},
            "normalizer_processor": {"stats": train_stats},
        },
        postprocessor_overrides={
            "device_processor": {"device": device_str},
            "unnormalizer_processor": {"stats": train_stats},
        },
    )


def train_smolvla(
    policy: SmolVLAPolicy,
    phase_lora_cfg: PhaseLoRAConfig,
    train_episodes: list,
    val_episodes: list,
    num_workers: int,
    device_str: str,
    train_stats: dict,
):
    DEVICE = torch.device(device_str)
    policy.to(DEVICE)

    # Load metadata
    meta = LeRobotDatasetMetadata(DATASET_ID)
    fps = meta.fps
    episode_lengths = build_episode_lengths(meta)
    register_signal_handlers()

    # PhaseLoRA action history and future chunk
    expected_steps = phase_lora_cfg.history_steps * phase_lora_cfg.chunk_prefix_steps

    history_deltas = [-i / fps for i in range(expected_steps, 0, -1)]

    chunk_deltas = [i / fps for i in range(policy.config.chunk_size)]

    delta_timestamps = {"action": history_deltas + chunk_deltas}

    # Training dataset
    train_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=train_episodes,
        delta_timestamps=delta_timestamps,
    )

    # Preprocessor
    train_preprocess, _postprocess = make_processors(policy, train_stats, DEVICE)

    # Training dataloader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
    )

    # Validation Loader
    validation_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=val_episodes,
        delta_timestamps=delta_timestamps,
    )

    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    val_preprocessor = train_preprocess

    # Optimizer
    trainable_params = [p for p in policy.parameters() if p.requires_grad]

    # phase_lora_modules = [m for m in policy.modules() if isinstance(m, PhaseLora)]
    msp_modules = [m for m in policy.modules() if isinstance(m, LoraMSPLinear)]
    # amp_context = (
    #     torch.amp.autocast("cuda", dtype=torch.bfloat16)
    #     if DEVICE.type == "cuda"
    #     else nullcontext()
    # )

    # pass in params of lora-sp non action expert
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=LEARNING_RATE,
        weight_decay=1e-2,
    )
    training_stats = Evaluation_Statistics()
    # Training loop
    policy.train()
    opt_step = 0
    micro_step = 0
    # epoch = 0
    running_loss = 0.0
    accum_task_loss = 0.0
    accum_spec_loss = 0.0
    accum_bal_loss = 0.0
    accum_z_loss = 0.0
    best_val_loss = float("inf")
    if not len(train_dataloader):
        raise RuntimeError("Empty training loader")
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    while opt_step < MAX_STEPS and not _STOP_REQUESTED:
        for raw_batch in train_dataloader:
            # Weak supervision targets
            route_label_p, route_label_e = compute_weak_supervision_labels(
                batch=raw_batch,
                episode_lengths=episode_lengths,
                expected_steps=expected_steps,
                cfg=phase_lora_cfg,
            )

            batch = train_preprocess(raw_batch)
            if "action_is_pad" in raw_batch:
                batch["action_is_pad"] = raw_batch["action_is_pad"].to(
                    batch["action"].device, dtype=torch.bool
                )
            if batch["action"].shape[1] != expected_steps + policy.config.chunk_size:
                raise ValueError(
                    "Expected concatenated history and future action chunk"
                )

            # Separate past and future actions
            router_action_history = batch["action"][:, :expected_steps, :]

            batch["action"] = batch["action"][:, expected_steps:, :]

            # Handle padding
            if "action_is_pad" in batch:
                hist_pad = batch["action_is_pad"][:, :expected_steps]

                router_action_history = router_action_history.masked_fill(
                    hist_pad.unsqueeze(-1), 0.0
                )

                batch["action_is_pad"] = batch["action_is_pad"][:, expected_steps:]

            batch["router_action_history"] = router_action_history
            batch["route_label_p"] = route_label_p.to(DEVICE)
            batch["route_label_e"] = route_label_e.to(DEVICE)

            # Forward and backward
            optimizer.zero_grad()

            flow_matching_loss, loss_dict = policy.forward(batch)
            is_accum_boundary = (micro_step + 1) % GRAD_ACCUMULATED_STEPS == 0

            # WE NEED TO PENALIZE THESE SOMEHOW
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
                else torch.tensor(0.0, device=DEVICE)
            )
            bal_loss = (
                torch.stack(bal_losses).mean()
                if bal_losses
                else torch.tensor(0.0, device=DEVICE)
            )
            z_loss = (
                torch.stack(z_losses).mean()
                if z_losses
                else torch.tensor(0.0, device=DEVICE)
            )
            router_loss = loss_dict.get("router_loss", 0.0)

            # TODO: BETTER WAY TO DO THIS PLS :(
            total_loss = (
                flow_matching_loss
                + 1e-2 * spec_loss
                + 1e-3 * bal_loss
                + 1e-2 * z_loss
                + 1e-1 * router_loss
            )
            # total_loss = flow_matching_loss + 1e-1 * (lora_sp_loss)

            graph_anchor = sum((p.sum() * 0.0) for p in trainable_params)
            total_loss = total_loss + graph_anchor
            scaled_loss = total_loss / GRAD_ACCUMULATED_STEPS

            scaled_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_norm=1.0, error_if_nonfinite=True
            )
            training_stats.grad_norms.append(grad_norm.item())
            training_stats.learning_rates.append(optimizer.param_groups[0]["lr"])
            if DEVICE.type == "cuda":
                training_stats.peak_vram_gb = max(
                    training_stats.peak_vram_gb,
                    torch.cuda.max_memory_allocated(DEVICE) / 1024**3,
                )

            optimizer.step()
            opt_step += 1

            # TODO: Training statistics

            flow_matching_loss = loss_dict["flow_matching_loss"]
            scaled_val = scaled_loss.detach().float().item()

            loss_value = flow_matching_loss.detach().float().item()
            spec_val = spec_loss.detach().float().item()
            bal_val = bal_loss.detach().float().item()
            z_val = z_loss.detach().float().item()
            training_stats.scaled_losses.append(scaled_val)

            running_loss += loss_value
            accum_task_loss += loss_value / GRAD_ACCUMULATED_STEPS
            accum_spec_loss += spec_val / GRAD_ACCUMULATED_STEPS
            accum_bal_loss += bal_val / GRAD_ACCUMULATED_STEPS
            accum_z_loss += z_val / GRAD_ACCUMULATED_STEPS

            training_stats.flow_matching_losses.append(flow_matching_loss)
            training_stats.router_losses.append(router_loss)
            training_stats.total_losses.append(flow_matching_loss.item())

            training_stats.route_p_means.append(loss_dict.get("route_p_mean", 0.0))
            training_stats.route_e_means.append(loss_dict.get("route_e_mean", 0.0))
            training_stats.flow_matching_losses.append(loss_value)
            training_stats.grad_norms.append(grad_norm)
            # training_stats.learning_rates.append(current_lr)
            training_stats.task_losses.append(accum_task_loss)
            training_stats.spec_losses.append(accum_spec_loss)
            training_stats.bal_losses.append(accum_bal_loss)
            training_stats.z_losses.append(accum_z_loss)
            if opt_step % LOG_EVERY_STEPS == 0:
                print(
                    f"Step {opt_step}/{MAX_STEPS}: FM={flow_matching_loss:.4f}, router={router_loss:.4f}",
                    flush=True,
                )
            # Periodic validation
            if opt_step % VAL_EVERY_STEPS == 0 or opt_step == MAX_STEPS:
                val_loss = validate_smolvla(
                    policy,
                    val_episodes,
                    validation_dataloader,
                    val_preprocessor,
                    device_str,
                    DEVICE,
                    num_workers,
                    expected_steps=expected_steps,
                )

                training_stats.avg_val_losses.append(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_phase_lora_checkpoint(policy, phase_lora_cfg, BEST_CKPT_PATH)

            accum_task_loss = 0.0
            accum_spec_loss = 0.0
            accum_bal_loss = 0.0
            accum_z_loss = 0.0

            # SIGTERM/SIGWARN before SIGKILL (interactive sessions)
            if _STOP_REQUESTED:
                save_phase_lora_checkpoint(policy, phase_lora_cfg, BEST_CKPT_PATH)
                training_stats.total_steps = opt_step
                dump_stats(train_stats=training_stats, test_stats=None)
                print("Cleanly exited after emergency checkpoint.", flush=True)
                return training_stats

            # TODO: Periodic checkpoint saving
            if opt_step % SAVE_EVERY_STEPS == 0:
                save_phase_lora_checkpoint(
                    policy,
                    phase_lora_cfg,
                    OUTPUT_DIR / f"step_{opt_step}.pt",
                )
            if opt_step >= MAX_STEPS:
                break

    # Save final checkpoint
    save_phase_lora_checkpoint(policy, phase_lora_cfg, CKPT_PATH)

    training_stats.total_steps = opt_step
    training_stats.avg_loss = float(np.mean(training_stats.flow_matching_losses))
    return training_stats


def training_normalization_stats(dataset, episodes):
    return dataset.meta.stats


def old_evaluation_run(rank: int = 16):

    cpu_count = os.cpu_count()
    workers = min(NUM_WORKERS, cpu_count)
    Path("outputs/training").mkdir(parents=True, exist_ok=True)
    device_str = (
        optimize_cuda_configuration()
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load dataset metadata
    meta = LeRobotDatasetMetadata(DATASET_ID)
    all_episodes = np.arange(meta.total_episodes)

    # Reproducible episode-level split
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled_episodes = rng.permutation(all_episodes)

    n = len(shuffled_episodes)

    train_end = int(0.80 * n)
    val_end = int(0.90 * n)

    train_episodes = shuffled_episodes[:train_end].tolist()
    validation_episodes = shuffled_episodes[train_end:val_end].tolist()
    test_episodes = shuffled_episodes[val_end:].tolist()

    if not all((train_episodes, validation_episodes, test_episodes)):
        raise ValueError("Need nonempty train, validation, and test splits")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "episode_splits.json", "w") as f:
        json.dump(
            {
                "train": train_episodes,
                "val": validation_episodes,
                "test": test_episodes,
            },
            f,
        )
    print(f"Total episodes: {n}")
    print(f"Train: {len(train_episodes)}")
    print(f"Validation: {len(validation_episodes)}")
    print(f"Test: {len(test_episodes)}")

    # Load pretrained policy
    smolvla = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device_str)

    # Configure PhaseLoRA
    action_dim = meta.features["action"]["shape"][0]

    phase_lora_cfg = PhaseLoRAConfig(
        rank=rank,
        alpha=16.0,
        n_action_steps=5,
        action_dim=action_dim,
        gripper_indices=(action_dim - 1,),
        p_loss_weight=0.2,
        e_loss_weight=0.2,
    )

    num_wrapped = apply_phase_lora(smolvla, phase_lora_cfg)
    print(f"Wrapped {num_wrapped} linear layers")

    expected_steps = phase_lora_cfg.history_steps * phase_lora_cfg.chunk_prefix_steps

    # Training normalization statistics
    train_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=train_episodes,
    )

    train_stats = training_normalization_stats(train_dataset, train_episodes)

    # Train and validate
    training_statistics: Evaluation_Statistics = train_smolvla(
        policy=smolvla,
        phase_lora_cfg=phase_lora_cfg,
        train_episodes=train_episodes,
        val_episodes=validation_episodes,
        num_workers=workers,
        device_str=device_str,
        train_stats=train_stats,
    )
    test_statistics = None
    # Test best validation checkpoint
    load_phase_lora_checkpoint(smolvla, BEST_CKPT_PATH, device=torch.device(device_str))

    if not _STOP_REQUESTED:
        # Test trained policy
        test_statistics: Evaluation_Statistics = test_smolvla(
            policy=smolvla,
            episodes=test_episodes,
            num_workers=workers,
            device_str=device_str,
            train_stats=train_stats,
            expected_steps=expected_steps,
        )

    # Save evaluation statistics
    dump_stats(
        train_stats=training_statistics,
        test_stats=test_statistics,
    )


def evaluation_run(rank: int = 16):
    cpu_count = os.cpu_count()
    workers = min(NUM_WORKERS, cpu_count)
    Path("outputs/training").mkdir(parents=True, exist_ok=True)
    device_str = (
        optimize_cuda_configuration()
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load dataset metadata
    meta = LeRobotDatasetMetadata(DATASET_ID)
    all_episodes = np.arange(meta.total_episodes)

    # Reproducible episode-level split
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled_episodes = rng.permutation(all_episodes)

    n = len(shuffled_episodes)

    train_end = int(0.80 * n)
    val_end = int(0.90 * n)

    train_episodes = shuffled_episodes[:train_end].tolist()
    validation_episodes = shuffled_episodes[train_end:val_end].tolist()
    test_episodes = shuffled_episodes[val_end:].tolist()

    if not all((train_episodes, validation_episodes, test_episodes)):
        raise ValueError("Need nonempty train, validation, and test splits")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "episode_splits.json", "w") as f:
        json.dump(
            {
                "train": train_episodes,
                "val": validation_episodes,
                "test": test_episodes,
            },
            f,
        )
    print(f"Total episodes: {n}")
    print(f"Train: {len(train_episodes)}")
    print(f"Validation: {len(validation_episodes)}")
    print(f"Test: {len(test_episodes)}")

    # Load pretrained policy
    smolvla = SmolVLAPolicy.from_pretrained(MODEL_ID).to(device_str)

    # Configure PhaseLoRA
    action_dim = meta.features["action"]["shape"][0]

    phase_lora_cfg = PhaseLoRAConfig(
        rank=RANK,
        alpha=16.0,
        n_action_steps=5,
        action_dim=action_dim,
        gripper_indices=(action_dim - 1,),
        p_loss_weight=0.2,
        e_loss_weight=0.2,
    )

    msp_cfg = LoraMSPConfig(
        r=LORA_SP_R,
        alpha=LORA_SP_ALPHA,
        num_experts=LORA_SP_NUM_EXPERTS,
        target_threshold=LORA_SP_TARGET_THRESHOLD,
        target_threshold_init=LORA_SP_TARGET_THRESHOLD,
        use_spec_loss=True,
    )

    apply_phase_lora(policy=smolvla, cfg=phase_lora_cfg)

    EXCLUDE_ACTION_EXPERT_PREFIXES = (
        "model.vlm_with_expert.lm_expert",
        "model.phase_router",
    )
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

    apply_lora_sp(
        model=smolvla,
        excluded_prefixes=EXCLUDE_ACTION_EXPERT_PREFIXES,
        target_prefixes=TRAINABLE_HEAD_PREFIXES,
        target_keywords=TARGET_KEYWORDS,
        msp_cfg=msp_cfg,
    )

    # Training normalization statistics
    train_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=train_episodes,
    )

    expected_steps = phase_lora_cfg.history_steps * phase_lora_cfg.chunk_prefix_steps
    train_stats = training_normalization_stats(train_dataset, train_episodes)

    # Train and validate
    training_statistics: Evaluation_Statistics = train_smolvla(
        policy=smolvla,
        phase_lora_cfg=phase_lora_cfg,
        train_episodes=train_episodes,
        val_episodes=validation_episodes,
        num_workers=workers,
        device_str=device_str,
        train_stats=train_stats,
    )
    test_statistics = None

    if not _STOP_REQUESTED:
        # Test trained policy
        test_statistics: Evaluation_Statistics = test_smolvla(
            policy=smolvla,
            episodes=test_episodes,
            num_workers=workers,
            device_str=device_str,
            train_stats=train_stats,
            expected_steps=expected_steps,
        )

    # Save evaluation statistics
    dump_stats(
        train_stats=training_statistics,
        test_stats=test_statistics,
    )


def main():
    evaluation_run(rank=16)


if __name__ == "__main__":
    main()
