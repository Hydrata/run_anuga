"""
Pydantic configuration model for scenario.json.

Usage::

    from run_anuga.config import ScenarioConfig

    config = ScenarioConfig.from_package("/path/to/package")
    print(config.run_label)        # "run_42_1_7"
    print(config.model_dump())     # dict, suitable for JSON serialisation
"""

from __future__ import annotations

import json
import os
from typing import Optional

from pydantic import BaseModel, field_validator

#: TASK-3638 (epic 3585, D16): the package capabilities this runner implements.
#: A package lists what it needs in scenario.json ``requires``; a runner that
#: lacks one must refuse the package rather than silently drop the input (an
#: older runner ignores unknown keys and would report a culvert-free run as a
#: success).
#: TASK-4351: + flow_algorithm. TASK-4364: + elevation_sampling (TASK-4357 implements the scenario's
#: ``elevation_sampling``; hydrata asks for it only for a centroid package, so an older runner refuses one
#: instead of seating it by footprint).
SUPPORTED_CAPABILITIES = frozenset({"culvert", "flow_algorithm", "elevation_sampling"})


class UnsupportedCapabilityError(ValueError):
    """scenario.json ``requires`` names a capability this runner does not have."""


def check_required_capabilities(scenario_config) -> list:
    """Return the package's ``requires`` list; raise if any entry is unsupported.

    Accepts the raw scenario.json dict. A missing or empty ``requires`` passes.
    """
    requires = (scenario_config or {}).get("requires") or []
    if isinstance(requires, str) or not isinstance(requires, (list, tuple)):
        raise UnsupportedCapabilityError(
            f"scenario.json 'requires' must be a list of capability names, got {requires!r}"
        )
    missing = sorted({str(name) for name in requires} - SUPPORTED_CAPABILITIES)
    if missing:
        raise UnsupportedCapabilityError(
            f"This package requires capability {', '.join(repr(m) for m in missing)}, which this "
            f"version of run_anuga does not support (supported: {', '.join(sorted(SUPPORTED_CAPABILITIES))}). "
            "Refusing to run rather than silently ignore it: upgrade run_anuga."
        )
    return list(requires)


class ScenarioConfig(BaseModel):
    """Validated configuration for an ANUGA flood simulation run."""

    format_version: str = "1.0"
    id: int = 0
    # TASK-5216: hydrata sends null for run_id (no Run yet), boundary (no
    # boundary layer) and duration (nullable on the model). boundary and
    # duration stay REQUIRED keys (no default) but accept null.
    run_id: Optional[int] = 0
    project: int = 0
    epsg: str
    boundary: Optional[str]
    duration: Optional[int]
    name: Optional[str] = None
    description: Optional[str] = None
    control_server: Optional[str] = None
    elevation: Optional[str] = None
    friction: Optional[str] = None
    # TASK-5114: keys hydrata's package serializer writes that run_anuga reads elsewhere (or only carries) but
    # had no declared field. extra="allow" hid the gap; hydrata's contract test now compares key sets.
    friction_raster: Optional[str] = None
    inflow: Optional[str] = None
    rainfall: Optional[str] = None
    building: Optional[str] = None
    # TASK-3586 legacy package key (deprecated): packages written before the
    # Structure -> Building rename point at the building-footprint file under
    # 'structure'. _load_package_data reads it as 'building' when the new key
    # is absent, so a stored package on S3 re-runs unchanged.
    structure: Optional[str] = None
    mesh_region: Optional[str] = None
    hydrology_status: Optional[str] = None
    catchment: Optional[str] = None
    nodes: Optional[str] = None
    links: Optional[str] = None
    store_mesh: bool = False
    resolution: Optional[float] = None
    max_rmse_tolerance: Optional[float] = None
    model_start: Optional[str] = None
    # TASK-1271 W4.3 — breaklines for mesh edge conformance
    breakline: Optional[str] = None
    # TASK-3638 (epic 3585) — culvert layer file and the capability guard list.
    culvert: Optional[str] = None
    requires: Optional[list[str]] = None
    # Default near-spacing (m) for breakline grading when no per-line value set.
    default_near_spacing: Optional[float] = 2.0
    # TASK-5114: 'footprint' | 'centroid' (run_anuga.elevation_sampling validates the value where it is read).
    elevation_sampling: Optional[str] = None
    # TASK-5114: 'DE0' | 'DE1' | ... (run_anuga.flow_algorithm validates the value where it is read).
    flow_algorithm: Optional[str] = None
    # TASK-1846 (hydrata): the cross-tool schema marker; format_version stays the pinned "1.0".
    schema_version: Optional[int] = None

    model_config = {"extra": "allow"}

    @field_validator("format_version")
    @classmethod
    def check_format_version(cls, v: str) -> str:
        if v != "1.0":
            raise ValueError(
                f"Unsupported format_version '{v}'. "
                "This version of run_anuga supports '1.0'."
            )
        return v

    @field_validator("requires")
    @classmethod
    def check_requires(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        check_required_capabilities({"requires": v})
        return v

    @property
    def run_label(self) -> str:
        """Label used for output directories and filenames."""
        return f"run_{self.project}_{self.id}_{self.run_id}"

    @classmethod
    def from_package(cls, package_dir: str) -> "ScenarioConfig":
        """Load and validate scenario.json from a package directory."""
        scenario_path = os.path.join(package_dir, "scenario.json")
        if not os.path.isfile(scenario_path):
            raise FileNotFoundError(
                f'Could not find "scenario.json" in {package_dir}'
            )
        with open(scenario_path) as f:
            data = json.load(f)
        return cls.model_validate(data)
