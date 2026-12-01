from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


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
    history_steps: int = 6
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

    def forward_pass_lora(self, x: Tensor) -> Tensor:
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
        while c_bp.ndim < lora.ndim:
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
    def __init__(self):
        super().__init__()


def main():
    print("PhaseLoRA training initialized.")
    REPO_ID = "lerobot/libero"

if __name__ == "__main__":
    main()
