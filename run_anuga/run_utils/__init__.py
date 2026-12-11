import argparse
import datetime
import glob
import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from run_anuga import defaults
from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter
from run_anuga.breakline_conditioner import condition_breaklines
from run_anuga.config import ScenarioConfig, check_required_capabilities
from run_anuga.culverts import (
    CULVERT_CAPABILITY,
    CulvertBuildError,
    check_culvert_placement,
    load_culverts,
)
from run_anuga.rain_check import tag_rain_operator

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


def make_video(input_directory_1, result_type):
    np = import_optional("numpy")
    rasterio = import_optional("rasterio")
    cv2 = import_optional("cv2")
    plt = import_optional("matplotlib.pyplot")
    pe = import_optional("matplotlib.patheffects")
    run_label_1 = os.path.basename(input_directory_1).replace('outputs', 'run')
    tif_files = glob.glob(f"{input_directory_1}/{run_label_1}_{result_type}_*.tif")
    tif_files = [tif_file for tif_file in tif_files if "_max" not in tif_file]
    tif_files.sort(key=lambda f: int(os.path.splitext(f)[0][-6:]))

    max_file = f"{input_directory_1}/{run_label_1}_{result_type}_max.tif"
    global_min = 0
    raster_data = rasterio.open(max_file).read(1)
    masked_data_raster_data = np.ma.masked_invalid(raster_data)
    global_max = masked_data_raster_data.max()
    image_files = list()
    image_directory = f"{input_directory_1}/videos"
    if not os.path.exists(image_directory):
        os.makedirs(image_directory, exist_ok=True)
    for i, file in enumerate(tif_files):
        raster = rasterio.open(file)
        data = raster.read(1)
        label = str(file).split('/')[-1]
        plt.figure(figsize=(10, 10))
        plt.imshow(data, cmap='viridis', vmin=global_min, vmax=global_max)
        plt.axis('off')
        plt.text(0, 0, label, color='white', fontsize=10, ha='left', va='top', path_effects=[pe.withStroke(linewidth=3, foreground='black')])
        img_file = f"{image_directory}/frame_{result_type}_{i:03d}.png"
        plt.savefig(img_file, dpi=300)
        image_files.append(img_file)
        plt.close()

    img = cv2.imread(image_files[0])
    height, width, _ = img.shape

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(f"{input_directory_1}/{run_label_1}_{result_type}.mp4", fourcc, 20.0, (width, height))

    for img_file in image_files:
        img = cv2.imread(img_file)
        out.write(img)
    out.release()


def make_comparison_video(input_directory_1, input_directory_2, result_type):
    np = import_optional("numpy")
    rasterio = import_optional("rasterio")
    cv2 = import_optional("cv2")
    plt = import_optional("matplotlib.pyplot")
    pe = import_optional("matplotlib.patheffects")
    run_label_1 = os.path.basename(input_directory_1).replace('outputs', 'run')
    run_label_2 = os.path.basename(input_directory_2).replace('outputs', 'run')

    tif_files_1 = glob.glob(f"{input_directory_1}/{run_label_1}_{result_type}_*.tif")
    tif_files_1 = sorted([tif_file for tif_file in tif_files_1 if "_max" not in tif_file],
                         key=lambda f: int(os.path.splitext(f)[0][-6:]))

    tif_files_2 = glob.glob(f"{input_directory_2}/{run_label_2}_{result_type}_*.tif")
    tif_files_2 = sorted([tif_file for tif_file in tif_files_2 if "_max" not in tif_file],
                         key=lambda f: int(os.path.splitext(f)[0][-6:]))

    assert len(tif_files_1) == len(tif_files_2), "Number of tif files in the two directories are not the same."

    max_file = f"{input_directory_1}/{run_label_1}_{result_type}_max.tif"
    global_min = 0
    raster_data = rasterio.open(max_file).read(1)
    masked_data_raster_data = np.ma.masked_invalid(raster_data)
    global_max = masked_data_raster_data.max()

    image_files_1 = list()
    image_files_2 = list()
    image_files_diff = list()

    image_directory_1 = f"{input_directory_1}/videos"
    image_directory_2 = f"{input_directory_2}/videos"
    image_directory_diff = f"{input_directory_1}/diff_videos"

    for directory in [image_directory_1, image_directory_2, image_directory_diff]:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    for i, (file_1, file_2) in enumerate(zip(tif_files_1, tif_files_2)):
        raster_1 = rasterio.open(file_1).read(1)
        raster_2 = rasterio.open(file_2).read(1)

        diff = np.abs(raster_2 - raster_1)

        for file, image_directory, image_files, data in [(file_1, image_directory_1, image_files_1, raster_1),
                                                         (file_2, image_directory_2, image_files_2, raster_2),
                                                         (None, image_directory_diff, image_files_diff, diff)]:
            plt.figure(figsize=(10, 10))
            if "diff" in image_directory:
                cmap = "RdBu"
            else:
                cmap = "viridis"
            plt.imshow(data, cmap=cmap, vmin=global_min, vmax=global_max)
            plt.axis('off')
            if file is not None:
                label = str(file).split('/')[-1]
                plt.text(0, 0, label, color='white', fontsize=10, ha='left', va='top',
                         path_effects=[pe.withStroke(linewidth=3, foreground='black')])
            img_file = f"{image_directory}/frame_{result_type}_{i:03d}.png"
            plt.savefig(img_file, dpi=100)
            image_files.append(img_file)
            plt.close()

    img1 = cv2.imread(image_files_1[0])
    img2 = cv2.imread(image_files_2[0])
    img_diff = cv2.imread(image_files_diff[0])

    largest_width = max([img1.shape[1], img2.shape[1], img_diff.shape[1]])
    height, _, _ = img1.shape

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(f"{input_directory_1}/{run_label_1}_{result_type}_difference.avi", fourcc, 20.0,
                          (3 * largest_width, height))

    for file1, file2, file_diff in zip(image_files_1, image_files_2, image_files_diff):
        img1 = cv2.imread(file1)
        img2 = cv2.imread(file2)
        img_diff = cv2.imread(file_diff)

        def pad_image(img):
            padding = ((0, 0), (0, largest_width - img.shape[1]), (0, 0))
            return np.pad(img, padding, mode='constant')

        img1 = pad_image(img1)
        img2 = pad_image(img2)
        img_diff = pad_image(img_diff)

        combined_img = np.concatenate((img1, img_diff, img2), axis=1)
        out.write(combined_img)

    out.release()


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
