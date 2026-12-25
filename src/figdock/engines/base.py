"""Unified BaseDockingEngine contract for all classic, GPU, and AI co-folding engines.

Anti-toy discipline:
  - Every engine MUST implement `check_available()` honestly.
  - Unavailable engines MUST return `available=False` with actionable install / remote_bundle instructions
    and NEVER fabricate mock docking scores or dummy poses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EngineStatus:
    name: str
    display_name: str
    category: str  # "classic_cpu" | "gpu_batch" | "ai_cofold" | "external_cli_optional"
    license: str
    installed: bool
    available: bool
    version: str | None = None
    executable_path: str | None = None
    bundled: bool = False
    supports_local: bool = False
    supports_remote_bundle: bool = True
    score_unit: str = ""
    notes: str = ""
    install_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PoseResult:
    ligand_id: str
    parent_id: str
    engine: str
    pose_rank: int
    sdf_path: str
    complex_cif_path: str | None = None
    # Strictly scale-separated physical / AI metrics (NEVER blended into fake kcal/mol!)
    vina_kcal_mol: float | None = None
    vinardo_kcal_mol: float | None = None
    boltz2_affinity_pred: float | None = None  # log10(IC50 uM) proxy
    boltz2_affinity_prob: float | None = None  # binary binder probability [0, 1]
    boltz2_iptm: float | None = None
    boltz2_ptm: float | None = None
    chai1_aggregate_score: float | None = None
    chai1_iptm: float | None = None
    gnina_cnn_score: float | None = None
    gnina_cnn_affinity: float | None = None
    rmsd_lb_a: float | None = None
    rmsd_ub_a: float | None = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseDockingEngine(ABC):
    """Abstract interface shared by Vina, Uni-Dock, Boltz-2, Chai-1, and optional external GNINA CLI."""

    engine_name: str = "base"

    prepare_inputs: Callable[..., dict[str, Any]]
    run_local: Callable[..., dict[str, Any]]
    export_remote_bundle: Callable[..., dict[str, Any]]

    @abstractmethod
    def check_available(self) -> EngineStatus:
        """Honestly probe whether this engine is usable locally right now."""

    @abstractmethod
    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        """Parse genuine engine outputs into scale-separated PoseResult records."""
