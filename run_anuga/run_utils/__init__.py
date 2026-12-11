import logging
import os
from dataclasses import dataclass
from typing import Optional

from run_anuga._logging import install_mname_filter

try:
    from celery.utils.log import get_task_logger
    logger = get_task_logger(__name__)
    from django.conf import settings
except ImportError:
    logger = logging.getLogger(__name__)
    settings = dict()

# Stamp anuga_core's mname/lnum record fields so run_anuga logs format cleanly
# when they propagate to anuga's root %(mname)s formatter (TASK-1276).
install_mname_filter(logger)


@dataclass
class RunContext:
    """Typed replacement for the (package_dir, username, password) tuple."""
    package_dir: str
    username: Optional[str] = None
    password: Optional[str] = None
    # Cached at run_sim startup so _report_run_error reuses the same config
    # the run started with even if scenario.json is overwritten mid-run.
    scenario_config: Optional[dict] = None


class _TelemetryLogHandler(logging.Handler):
    """Logging handler that ships formatted records as typed ``log`` events
    (TASK-2672, epic 2662 D4/D6).

    THE web log channel (TASK-2681 deleted the ``/log/``-POSTing alternative
    it replaced), armed by run_and_report when a ``TelemetryClient`` exists
    (HYDRATA_PROCESS_ID present): each record becomes ONE
    ``log`` event which the server folds into the bounded Process.log and
    fans out to Run.log during the migration window. Rank-0 only by
    construction — the client only exists on rank 0, and ``setup_logger``
    additionally installs NO web/telemetry handler on rank>0 (this is what
    kills the 32x startup-spam class).

    The client is fail-open (``post_event`` returns bool, never raises), so
    ``emit`` cannot break the run loop; ``close`` is a no-op because the
    client + watchdog lifecycle is owned by run_and_report.
    """

    def __init__(self, telemetry_client):
        super().__init__()
        self._client = telemetry_client

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._client.log(self.format(record))
        except Exception:  # pragma: no cover — client is fail-open already
            self.handleError(record)


def setup_logger(input_data, username=None, password=None, batch_number=1,
                 telemetry_client=None):
    if not username or not password:
        username = os.environ.get('COMPUTE_USERNAME')
        password = os.environ.get('COMPUTE_PASSWORD')
    # Create handlers
    file_handler = logging.FileHandler(os.path.join(input_data['output_directory'], f'run_anuga_{batch_number}.log'))
    file_handler.setLevel(logging.DEBUG)

    # Avoid duplicate handlers when run_sim() is called multiple times.
    # Close removed network handlers so their owned Session connection pool
    # is released (the V2 handler below owns a requests.Session); FileHandler
    # also benefits from close() flushing/closing its file descriptor.
    for h in logger.handlers[:]:
        if isinstance(h, (logging.FileHandler, _TelemetryLogHandler)):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:  # pragma: no cover — defensive, never break setup
                pass

    # Add handlers to the logger
    logger.addHandler(file_handler)

    # TASK-2672 (epic 2662 D6): web log shipping is RANK-0 ONLY. Every MPI
    # rank runs run_sim -> setup_logger, and pre-2672 each installed its own
    # web handler, so a 32-rank Batch job POSTed 32 copies of every log line
    # (the '32x startup spam'). Rank>0 keeps file logging only. Lazy import —
    # run_utils must not import _handoff at module load.
    from run_anuga._handoff import _is_mpi_rank_zero
    if not _is_mpi_rank_zero():
        logger.setLevel(logging.DEBUG)
        return logger

    if telemetry_client is not None:
        # THE web log channel (TASK-2672): one typed `log` event per record;
        # the server folds to the bounded Process.log + fans out to Run.log.
        # TASK-2681 (W4.1) removed the legacy alternative — _V2LogHandler
        # shipped records to /api/v2/anuga/runs/<id>/log/, now a 410
        # tombstone. Without a telemetry client, logging stays file/console
        # only (standalone CLI / non-Batch): that is the honest degrade, not
        # a second dialect.
        telemetry_handler = _TelemetryLogHandler(telemetry_client)
        telemetry_handler.setLevel(logging.DEBUG)
        logger.addHandler(telemetry_handler)

    logger.setLevel(logging.DEBUG)
    return logger


# Re-exports: names that non-test importers (run_anuga and hydrata) take from run_anuga.run_utils.
# The submodules import after logger/settings are bound (postprocess reads settings from here).
from run_anuga.run_utils.forcing import (  # noqa: E402, F401
    apply_inflows_to_domain,
    apply_negative_depth_protection,
    apply_raised_elevation_correction,
    build_time_boundary_function,
    compute_yieldstep,
    make_frictions,
    make_raised_elevation_pairs,
)
from run_anuga.run_utils.mesh import (  # noqa: E402, F401
    MESH_REGION_UNITS_KEY,
    MESH_REGION_UNITS_LENGTH_M,
    MeshRegionUnitsUnmarked,
    assert_raster_has_no_nodata_inside_boundary,
    compute_mesh_qa,
    create_anuga_mesh,
    extract_boundary_condition_types,
    get_utm_geo_reference,
    make_interior_holes_and_tags,
    make_interior_regions,
)
from run_anuga.run_utils.outline import (  # noqa: E402, F401
    FEATURE_OUTSIDE_ERROR,
    OUTLINE_DUPLICATE_ERROR,
    OUTLINE_GAP_ERROR,
    OUTLINE_INVALID_ERROR,
    OUTLINE_SNAP_METRES,
    _canonical_outline_parts,
    _chain_joins,
    _chain_outline_parts,
    _oriented_pts,
    _outline_parts,
    check_water_features_inside_outline,
    create_boundary_polygon_from_boundaries,
)
from run_anuga.run_utils.package_io import (  # noqa: E402, F401
    _load_package_data,
    setup_input_data,
)
from run_anuga.run_utils.postprocess import (  # noqa: E402, F401
    generate_stac,
    post_process_sww,
)
from run_anuga.run_utils.viz import (  # noqa: E402, F401
    make_comparison_video,
    make_video,
)
