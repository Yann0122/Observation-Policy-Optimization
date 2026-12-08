# Copyright 2026 ModelBest Inc. and/or its affiliates
# Licensed under the Apache License, Version 2.0

from dataclasses import dataclass, field
from typing import List, Optional

from verl.base_config import BaseConfig

__all__ = ["LossConfig"]


@dataclass
class LossConfig(BaseConfig):
    """Loss configuration for SFT/geo loss.

    use_geo_loss: enable geometry-aware token loss
    geo_loss_loc_token_ids: location token vocab ids (0..N-1). If None, trainer will try to fill from tokenizer.
    geo_loss_coef: lambda for geometry loss term
    geo_loss_only: if True, only geometry loss is applied on location tokens; otherwise CE + lambda*geo
    geo_mass_coef: coefficient for mass constraint penalty (avoiding "escape" to non-loc tokens)
    geo_mass_eps: epsilon for numerical stability in mass constraint log calculation
    geo_use_conditional: if True, use conditional expectation for geo loss (recommended)
    """

    use_geo_loss: bool = False
    geo_loss_loc_token_ids: Optional[List[int]] = field(default=None)
    geo_loss_coef: float = 0.5
    geo_loss_only: bool = False

    # === 质量约束（mass constraint）相关参数 ===
    geo_mass_coef: float = 1.0  # 权重系数，用于质量约束（防止“逃逸”到非 loc token）
    geo_mass_eps: float = 1e-8  # 防止 log(0) 导致的数值问题

    # === 是否使用条件期望（强烈推荐） ===
    geo_use_conditional: bool = True  # 使用条件期望计算几何项，推荐开启
