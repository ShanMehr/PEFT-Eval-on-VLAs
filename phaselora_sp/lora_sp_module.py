import importlib.util
import sys
import types
from pathlib import Path

from torch import nn

# Resolve LoRA-SP repository relative to this file
lora_sp_root = (Path(__file__).resolve().parent.parent / "LoRA-SP").resolve()

lora_msp_path = lora_sp_root / "common" / "policies" / "lora_msp.py"

# Validate paths
if not lora_sp_root.is_dir():
    raise FileNotFoundError(f"LoRA-SP repository not found: {lora_sp_root}")

if not lora_msp_path.is_file():
    raise FileNotFoundError(f"LoRA-MSP implementation not found: {lora_msp_path}")

# Add LoRA-SP repository to Python module search path
if str(lora_sp_root) not in sys.path:
    sys.path.insert(0, str(lora_sp_root))

# Register common package
if "common" not in sys.modules:
    common_pkg = types.ModuleType("common")
    common_pkg.__path__ = [str(lora_sp_root / "common")]
    sys.modules["common"] = common_pkg

# Register common.policies package
if "common.policies" not in sys.modules:
    policies_pkg = types.ModuleType("common.policies")
    policies_pkg.__path__ = [str(lora_sp_root / "common" / "policies")]
    sys.modules["common.policies"] = policies_pkg

# Dynamically import LoRA-MSP
spec = importlib.util.spec_from_file_location(
    "common.policies.lora_msp",
    lora_msp_path,
)

if spec is None or spec.loader is None:
    raise ImportError(f"Unable to create import specification: {lora_msp_path}")

lora_msp_mod = importlib.util.module_from_spec(spec)

sys.modules["common.policies.lora_msp"] = lora_msp_mod

spec.loader.exec_module(lora_msp_mod)

LoraMSPConfig = lora_msp_mod.LoraMSPConfig
LoraMSPLinear = lora_msp_mod.LoraMSPLinear


def _matches(name: str, prefixes: tuple[str, ...]) -> bool:
    # only match if exact or prefix
    return any(name == p or name.startswith(f"{p}.") for p in prefixes if p)


def apply_lora_sp(
    model: nn.Module,
    msp_cfg: LoraMSPConfig,
    target_keywords: tuple[str, ...],
    target_prefixes: tuple[str, ...],
    excluded_prefixes: tuple[str, ...],
) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        # only wrap attention
        if not isinstance(module, nn.Linear) or _matches(name, excluded_prefixes):
            continue
        # only match prefix
        if not (name.endswith(target_keywords) or _matches(name, target_prefixes)):
            continue

        # only wrap no grad
        module.requires_grad_(False)
        parent_name, _, attr_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model

        wrapped = LoraMSPLinear(module, msp_cfg).to(module.weight.device)
        wrapped.update_router_weight_ema_flag = True
        setattr(parent, attr_name, wrapped)
        replaced += 1

    # make sure we even replaceing
    assert replaced > 0, "LoRA-SP wrapped 0 layers"
    return replaced
