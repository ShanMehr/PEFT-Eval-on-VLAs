from dataclasses import dataclass, field
from pathlib import Path

from common.policies.lora import LoraConfig
from common.policies.lora_ada import LoraADAConfig
from common.policies.lora_moe import LoraMoEConfig
from common.policies.lora_msp import LoraMSPConfig


@dataclass
class ExtendedConfig:
    core: str = "vanilla"
    target_keywords: list[str] = field(default_factory=lambda: ["all-linear"])
    pretrained_expert: bool = False
    lora_cfg: LoraConfig | None = None

    adapter_file_path: list[str | Path] | None = None
    aux_loss_cfg: dict | None = None
    is_train: bool = True

    expert_source: str | None = "lora"

    def match_cfg(self):
        if self.core in ["vanilla"]:
            return None
        elif self.core in ["lora", "qlora"]:
            return LoraConfig()
        elif self.core in ["lora_moe", "qlora_moe"]:
            return LoraMoEConfig()
        elif self.core in ["lora_msp", "qlora_msp"]:
            return LoraMSPConfig()
        elif self.core in ["lora_ada", "qlora_ada"]:
            return LoraADAConfig()
        else:
            raise ValueError(f"Unknown core: {self.core}")

    @property
    def use_moe(self) -> bool:
        if self.core in ["vanilla", "lora", "qlora", "lora_ada", "qlora_ada"]:
            return False
        elif self.core in ["lora_moe", "qlora_moe", "lora_msp", "qlora_msp"]:
            return True
        else:
            raise ValueError(f"Unknown core: {self.core}")

    @property
    def use_adapters(self) -> bool:
        return self.core in [
            "lora",
            "qlora",
            "lora_moe",
            "qlora_moe",
            "lora_msp",
            "qlora_msp",
            "lora_ada",
            "qlora_ada",
        ]
