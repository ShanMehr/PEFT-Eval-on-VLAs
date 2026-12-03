import inspect
import types
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from torch import Tensor, nn
from torch.utils.data import DataLoader

import json
import math
import os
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
from torch.utils.data import DataLoader


warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
OUTPUT_DIR = Path("./outputs/smolvla_qlora_libero_train")
BATCH_SIZE = 4  # set to a higher value like 15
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


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

import torch

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# Signal handling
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
            route_pe = ctx.get("route_pe")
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


def save_phase_lora_checkpoint(
    policy: nn.Module,
    cfg: PhaseLoRAConfig,
    path: str | Path,
) -> None:
    """Save all trainable PhaseLoRA weights (adapters, router, and unfrozen I/O projections)."""
    trainable_keys = [
        name for name, param in policy.named_parameters() if param.requires_grad
    ]
    full_state = policy.state_dict()
    trainable_state = {k: full_state[k].detach().cpu() for k in trainable_keys}

    io_shapes = {
        "action": tuple(policy.config.output_features["action"].shape),
        "state": tuple(policy.config.input_features["observation.state"].shape),
    }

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

    apply_phase_lora(policy, cfg)

    incompatible = policy.load_state_dict(ckpt["state_dict"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys in PhaseLoRA checkpoint: {incompatible.unexpected_keys}"
        )
    expected_keys = set(ckpt.get("trainable_keys", ckpt["state_dict"].keys()))
    missing_trained = expected_keys.intersection(incompatible.missing_keys)
    if missing_trained:
        raise RuntimeError(
            f"Missing trained PhaseLoRA keys when loading checkpoint: {sorted(missing_trained)}"
        )

    if device is not None:
        policy.to(device)
    return cfg


def register_signal_handlers():
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _handle_signal)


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
    router_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)
    spectral_loss: list[float] = field(default_factory=list)
    balance_loss: list[float] = field(default_factory=list)

    # performance statistics
    peak_vram_gb: float = 0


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

    smolva_policy.model.vlm_with_expert = get_peft_model(
        smolva_policy.model.vlm_with_expert, lora_config
    )
    smolva_policy.model.vlm_with_expert.print_trainable_parameters()

    return smolva_policy


def train_phaselora_old():
    # --- Training Setup ---
    REPO_ID = "lerobot/libero"
    CKPT_PATH = Path("smolvla_phase_lora.pt")
    BATCH_SIZE = 2
    NUM_STEPS = 100
    LR = 1e-4

    # Load metadata first so we can sync policy feature shapes before creating processors
    meta = LeRobotDatasetMetadata(REPO_ID)
    fps = meta.fps
    action_shape = tuple(meta.features["action"]["shape"])
    state_shape = tuple(meta.features["observation.state"]["shape"])
    action_dim = action_shape[0]
    episode_lengths = build_episode_lengths(meta)

    # Load pretrained SmolVLA and sync LIBERO action/state shapes
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero").to(DEVICE)

    phase_lora_cfg = PhaseLoRAConfig(
        rank=16,
        alpha=16.0,
        n_action_steps=5,
        action_dim=action_dim,
        gripper_indices=(action_dim - 1,),
        p_loss_weight=0.2,
        e_loss_weight=0.2,
    )

    # Inject PhaseLoRA and unfreeze embodiment I/O projections
    num_wrapped = apply_phase_lora(policy, phase_lora_cfg)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    print(
        f"Wrapped {num_wrapped} linear layers in lm_expert "
        f"(action_dim={action_dim}, state_dim={state_shape[0]}, "
        f"trainable_params={trainable_count:,})"
    )

    # Load dataset with BOTH past action history and future action chunk
    expected_steps = phase_lora_cfg.history_steps * phase_lora_cfg.chunk_prefix_steps
    history_deltas = [-i / fps for i in range(expected_steps, 0, -1)]
    chunk_deltas = [i / fps for i in range(policy.config.chunk_size)]

    dataset = LeRobotDataset(
        REPO_ID,
        delta_timestamps={"action": history_deltas + chunk_deltas},
    )

    # Build preprocessor targeting DEVICE using the synced policy.config
    preprocess, _ = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path="HuggingFaceVLA/smolvla_libero",
        dataset_stats=meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
        postprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
    )

    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-2)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    # Training loop
    policy.train()
    step = 0
    while step < NUM_STEPS:
        for batch in dataloader:
            # for old_key, new_key in RENAME_MAP.items():
            #     if old_key in batch:
            #         batch[new_key] = batch.pop(old_key)

            # Compute weak supervision targets from raw metadata/actions before normalization
            route_label_p, route_label_e = compute_weak_supervision_labels(
                batch=batch,
                episode_lengths=episode_lengths,
                expected_steps=expected_steps,
                cfg=phase_lora_cfg,
            )

            batch = preprocess(batch)

            # Split normalized action sequence into past router history and future target chunk
            router_action_history = batch["action"][:, :expected_steps, :]
            batch["action"] = batch["action"][:, expected_steps:, :]

            if "action_is_pad" in batch:
                hist_pad = batch["action_is_pad"][:, :expected_steps]
                router_action_history = router_action_history.masked_fill(
                    hist_pad.unsqueeze(-1), 0.0
                )
                batch["action_is_pad"] = batch["action_is_pad"][:, expected_steps:]

            batch["router_action_history"] = router_action_history
            batch["route_label_p"] = route_label_p.to(device=DEVICE)
            batch["route_label_e"] = route_label_e.to(device=DEVICE)

            optimizer.zero_grad()
            loss, loss_dict = policy.forward(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

            if step % 20 == 0:
                print(
                    f"step {step:4d}/{NUM_STEPS} | loss: {loss.item():.4f} "
                    f"| router_loss: {loss_dict.get('router_loss', 0.0):.4f} "
                    f"| P: {loss_dict.get('route_p_mean', 0.0):.3f} "
                    f"| E: {loss_dict.get('route_e_mean', 0.0):.3f}"
                )

            step += 1
            if step >= NUM_STEPS:
                break

    # Save all trained parameters (PhaseLoRA + router + unfrozen I/O projections)
    save_phase_lora_checkpoint(policy, phase_lora_cfg, CKPT_PATH)
    print(f"Saved PhaseLoRA checkpoint to {CKPT_PATH}")


def evaluation_run(rank: int = 16):
    # train_phaselora_old()


def main():
    evaluation_run()


if __name__ == "__main__":
    main()
