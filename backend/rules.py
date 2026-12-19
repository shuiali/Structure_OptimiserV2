"""Unified Pydantic configuration for the Pure-MILP Discovery Engine."""
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SolverRules(BaseModel):
    """Single source of truth for all MILP, scenario, and sweep parameters."""

    # Leg & quantity bounds (B=2 bits -> qty in {1, 2, 3})
    qty_ub: int = Field(default=3, ge=1, le=3)
    min_legs: int = Field(default=2, ge=1, le=12)
    max_legs: int = Field(default=12, ge=1, le=12)

    # Plateau & core thresholds
    plateau_sd: float = Field(default=1.3, ge=0.1, le=4.0)
    plateau_target_sd: float = Field(default=2.0, ge=0.1, le=4.0)
    plateau_eps_bpr: float = Field(default=0.005, ge=-1.0, le=1.0)
    core_eps_bpr: float = Field(default=0.0, ge=-1.0, le=1.0)

    # BPR bounds & model
    bpr_min: float = Field(default=250.0, ge=1.0)
    bpr_ub: float = Field(default=60000.0, ge=1.0)
    bpr_model: Literal["conservative", "regt_intrinsic"] = "conservative"

    # Execution slippage & fees
    phi_entry: float = Field(default=0.25, ge=0.0, le=1.0)
    phi_exit: float = Field(default=0.25, ge=0.0, le=1.0)
    fee_per_side: float = Field(default=1.50, ge=0.0)
    rv_iv_ratio: float = Field(default=0.85, ge=0.50, le=1.50)

    # Optional velocity & front-theta toggles (OFF by default)
    velocity_on: bool = False
    rho_min: float = Field(default=0.12, ge=0.0)
    theta_min: float = Field(default=0.0020, ge=0.0)
    short_front_theta: bool = False

    # Tail & outward-slope parameters
    lambda_tail_2p2: float = Field(default=1.0, ge=0.0)
    lambda_tail_2p5: float = Field(default=1.5, ge=0.0)
    kappa_slope: float = Field(default=1.0, ge=0.0)

    # Objective weights
    obj_lambda_bpr: float = Field(default=0.12, ge=0.0)
    obj_lambda_tail: float = Field(default=0.25, ge=0.0)
    obj_lambda_theta: float = Field(default=0.50, ge=0.0)
    obj_omega_tiebreak: float = Field(default=15.0, ge=0.0)

    # Enumeration & relaxation controls
    primitive_only: bool = True
    allow_relaxation: bool = True
    node_limit: int = Field(default=2_000, ge=1)
    fast_first_pass_nodes: int = Field(default=150, ge=1)
    mip_rel_gap: float = Field(default=1e-4, ge=0.0)
    mip_abs_gap: float = Field(default=1e-6, ge=0.0)
    min_score: float = 0.0
    seed: int = 0
    workers: int = Field(
        default_factory=lambda: min(4, max(1, (os.cpu_count() or 2) - 1)),
        ge=1,
    )

    # 2-Wave sweep controls
    include_triples: bool = True
    triples_anchor_mode: Literal["smart_weekly_monthly", "all_expirations"] = (
        "smart_weekly_monthly"
    )

    # Set True only at Relaxation R5
    drop_anti_core: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SolverRules":
        if self.min_legs > self.max_legs:
            raise ValueError("min_legs must be <= max_legs")
        if self.bpr_min > self.bpr_ub:
            raise ValueError("bpr_min must be <= bpr_ub")
        return self
