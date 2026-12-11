import datetime
import glob
import logging
import os
import shutil
from pathlib import Path
from urllib.parse import urlparse

from run_anuga import defaults
from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter
from run_anuga.run_utils import settings
from run_anuga.run_utils.mesh import make_interior_holes_and_tags
from run_anuga.run_utils.package_io import setup_input_data

logger = logging.getLogger(__name__)
install_mname_filter(logger)


def apply_engine_peaks_to_max_rasters(util, *, sww_path, run_label, output_quantities,
                                      make_geotif_base_kwargs):
    """TASK-3772 (epic 3585): rebuild the ``*_max.tif`` rasters from the
    engine's per-step maxima (``max_*_c`` in the SWW), when present.

    Each engine centroid array is gridded through Make_Geotif's 3-column xyz
    path (the same CellSize, bounding polygon, holes, IDW k and NaN nodata as
    the frame-max pass; the centroid set, hence the grid, is identical).
    depth / velocity / stage take the cell-wise max with the frame-max raster,
    so a true-peak raster is never below a saved frame; depthIntegratedVelocity
    is replaced (see peaks.RASTER_COMBINE_WITH_FRAMES). Filenames unchanged.
    Every ``*_max.tif`` is tagged ``peak_basis`` = engine_per_step or
    saved_frames ("max over saved frames").

    Returns the basis string. Never raises for a missing raster (Make_Geotif
    mocked, or a quantity it did not write): that quantity is skipped.
    """
    import tempfile

    import numpy as np

    from run_anuga import peaks

    output_dir = make_geotif_base_kwargs['output_dir']
    engine = peaks.read_engine_peaks(sww_path)
    basis = peaks.ENVELOPE_SOURCE_FRAMES if engine is None else peaks.ENVELOPE_SOURCE_ENGINE
    rasterio = import_optional("rasterio")
    if engine is None:
        logger.info("true peaks: SWW has no engine max arrays; *_max.tif = %s", peaks.FRAME_MAX_LABEL)
    else:
        cx, cy = peaks.read_centroid_xy(sww_path)
        grid_kwargs = {
            k: v for k, v in make_geotif_base_kwargs.items()
            if k not in ('swwFile', 'output_quantities', 'output_dir')
        }
        with tempfile.TemporaryDirectory(prefix='true_peaks_', dir=output_dir) as tmp_dir:
            for quantity in output_quantities:
                var = peaks.RASTER_QUANTITY_TO_ENGINE.get(quantity)
                if var is None:
                    continue
                values = np.nan_to_num(engine[var], nan=0.0)
                xyz = np.column_stack([cx, cy, values])
                util.Make_Geotif(swwFile=xyz, output_quantities=[quantity], output_dir=tmp_dir, **grid_kwargs)
                engine_tif = os.path.join(tmp_dir, f'PointData_{quantity}.tif')
                max_tif = os.path.join(output_dir, f'{run_label}_{quantity}_max.tif')
                if not os.path.isfile(engine_tif):
                    logger.warning("true peaks: Make_Geotif wrote no %s; %s left as is", engine_tif, max_tif)
                    continue
                if quantity in peaks.RASTER_COMBINE_WITH_FRAMES and os.path.isfile(max_tif):
                    with rasterio.open(engine_tif) as eng_ds, rasterio.open(max_tif) as frame_ds:
                        eng = eng_ds.read(1)
                        frame = frame_ds.read(1)
                        profile = frame_ds.profile
                    if eng.shape != frame.shape:
                        logger.warning(
                            "true peaks: %s grid %s != frame grid %s; keeping the frame-max raster",
                            quantity, eng.shape, frame.shape,
                        )
                        continue
                    with rasterio.open(max_tif, 'w', **profile) as out_ds:
                        out_ds.write(np.fmax(eng, frame), 1)
                else:
                    shutil.move(engine_tif, max_tif)
        logger.info("true peaks: *_max.tif rebuilt from the engine per-step maxima")
    for quantity in output_quantities:
        max_tif = os.path.join(output_dir, f'{run_label}_{quantity}_max.tif')
        if os.path.isfile(max_tif):
            with rasterio.open(max_tif, 'r+') as ds:
                ds.update_tags(
                    peak_basis=basis,
                    peak_basis_label=(
                        'max over solver timesteps' if basis == peaks.ENVELOPE_SOURCE_ENGINE
                        else peaks.FRAME_MAX_LABEL
                    ),
                )
    return basis


def post_process_sww(
    package_dir,
    run_args=None,
    output_raster_resolution=None,
    domain=None,
    legacy_per_timestep_tifs=False,
):
    """Post-process a completed run's SWW: max-envelope rasters + playback
    store (TASK-2622, W1.1, epic 2618).

    Parameters
    ----------
    domain : anuga.Domain, optional
        The LIVE domain object, when this is called from run.py's rank-0
        seam right after evolve() (before the domain is torn down). Lets the
        playback-store exporter read domain.minimum_allowed_height /
        flow_algorithm directly (schema §5 "read from the run's domain at
        export") instead of falling back to anuga.config module defaults.
        None for CLI/offline re-exports from an already-archived package.
    legacy_per_timestep_tifs : bool, optional
        TASK-2622 REMOVED the myTimeStep='all' Make_Geotif pass by default
        (~400 griddata interpolations per run, replaced by the playback
        store) — pass True to regenerate the old per-timestep TIFs for the
        deprecated cmd_viz/cmd_upload CLI consumers (CLI: run-anuga
        post-process --legacy-per-timestep-tifs). The myTimeStep='max' pass
        below is UNCHANGED either way.
    """
    # TASK-1143: ANUGA result rasters (depth/velocity/depthIntegratedVelocity/stage)
    # intentionally keep NaN as their nodata value, NOT -9999.  NaN is propagated
    # by Make_Geotif (plot_utils.py nodata=numpy.nan) and relied upon by make_video
    # (np.ma.masked_invalid) and make_raster_diff (--NoDataValue=nan).  Switching to
    # -9999 would break both without any benefit — result layers are single-coverage
    # per run so there is no overlapping-edge problem.  The assertion block below
    # guards against a future anuga_core default flip.
    anuga = import_optional("anuga")
    util = anuga.utilities.plot_utils
    output_quantities = ['depth', 'velocity', 'depthIntegratedVelocity', 'stage']
    input_data = setup_input_data(package_dir)
    logger.info(f'Generating output rasters on {anuga.myid}...')
    resolutions = list()
    if input_data.get('mesh_region'):
        for feature in input_data.get('mesh_region').get('features') or list():
            resolutions.append(feature.get('properties').get('resolution'))
    logger.info(f'{resolutions=}')
    if len(resolutions) == 0:
        resolutions = [input_data.get('resolution') or 1000]
    finest_grid_resolution = min(resolutions)
    logger.info(f'raster output resolution: {finest_grid_resolution}m')

    epsg_integer = int(input_data['scenario_config'].get("epsg").split(":")[1]
                       if ":" in input_data['scenario_config'].get("epsg")
                       else input_data['scenario_config'].get("epsg"))
    interior_holes, _ = make_interior_holes_and_tags(input_data)
    # TASK-2622 simplify pass: the 'all' (opt-in only, legacy) and 'max'
    # (always-on) Make_Geotif calls below differ ONLY in myTimeStep — shared
    # base kwargs, no semantic change from the two-separate-calls form.
    make_geotif_base_kwargs = dict(
        swwFile=f"{input_data['output_directory']}/{input_data['run_label']}.sww",
        output_quantities=output_quantities,
        CellSize=finest_grid_resolution,
        lower_left=None,
        upper_right=None,
        EPSG_CODE=epsg_integer,
        proj4string=None,
        velocity_extrapolation=True,
        min_allowed_height=defaults.MIN_ALLOWED_HEIGHT_M,
        output_dir=input_data['output_directory'],
        bounding_polygon=input_data['boundary_polygon'],
        internal_holes=interior_holes,
        verbose=False,
        k_nearest_neighbours=defaults.K_NEAREST_NEIGHBOURS,
        creation_options=[],
    )
    if legacy_per_timestep_tifs:
        # TASK-2622: opt-in only — the per-timestep TIFs this pass produces
        # are superseded by the playback store below for every NEW
        # consumer; kept for the deprecated cmd_viz/cmd_upload CLI path.
        util.Make_Geotif(myTimeStep='all', **make_geotif_base_kwargs)
    util.Make_Geotif(myTimeStep='max', **make_geotif_base_kwargs)
    # TASK-3772: when the SWW carries the engine's per-step maxima, rebuild the
    # *_max.tif rasters from them (same grid / IDW / NaN nodata, same names).
    apply_engine_peaks_to_max_rasters(
        util,
        sww_path=make_geotif_base_kwargs['swwFile'],
        run_label=input_data['run_label'],
        output_quantities=output_quantities,
        make_geotif_base_kwargs=make_geotif_base_kwargs,
    )

    # TASK-1143: guard against a future anuga_core default flip away from NaN.
    # Re-open the *_max.tif outputs and assert band 1 nodata is NaN.
    import math
    _rasterio = import_optional("rasterio")
    for _quantity in output_quantities:
        _max_tif = os.path.join(
            input_data['output_directory'],
            f"{input_data['run_label']}_{_quantity}_max.tif",
        )
        if os.path.isfile(_max_tif):
            with _rasterio.open(_max_tif) as _ds:
                _nodata = _ds.nodata
            assert _nodata is not None and math.isnan(_nodata), (
                f"Result raster '{_max_tif}' nodata is {_nodata!r}; expected NaN. "
                "ANUGA result rasters intentionally use NaN nodata — do not switch to -9999."
            )

    video_dir = f"{input_data['output_directory']}/videos/"
    if os.path.isdir(video_dir):
        shutil.rmtree(video_dir)
    logger.info('Successfully generated depth, velocity, momentum outputs')

    # TASK-2622 (W1.1, epic 2618) — SWW -> quantized playback-store export,
    # while the SWW is still local. Import-guarded + never raises: a missing
    # zarr or any export failure degrades to a logged warning, never a
    # failed run (see run_anuga.playback_store.export_playback_store).
    from run_anuga.playback_store import (
        PLAYBACK_SPATIAL_ORDER_ENV,
        PLAYBACK_TEMPORAL_DELTA_ENV,
        export_playback_store,
        playback_feature_enabled,
    )
    # Epic 2981 kill switches: a Batch jobdef env var turns either feature off
    # without a rebake (see playback_store.PLAYBACK_*_ENV).
    spatial_order = playback_feature_enabled(PLAYBACK_SPATIAL_ORDER_ENV)
    temporal_delta = playback_feature_enabled(PLAYBACK_TEMPORAL_DELTA_ENV)
    logger.info(f"playback_store export: spatial_order={spatial_order} temporal_delta={temporal_delta}")
    playback_result = export_playback_store(
        input_data=input_data,
        sww_path=f"{input_data['output_directory']}/{input_data['run_label']}.sww",
        output_dir=input_data['output_directory'],
        domain=domain,
        upload=True,
        spatial_order=spatial_order,
        temporal_delta=temporal_delta,
    )
    logger.info(f"playback_store export result: {playback_result}")


def reprocess_from_archived_sww(
    bucket: str,
    sww_key: str,
    *,
    output_dir: "str | Path | None" = None,
    quantity: str = "depth",
    cell_size: float = 10.0,
    epsg_code: int = 32754,
) -> "Path":
    """Fetch a .sww from the cold-archive S3 prefix and regenerate a max raster.

    W2 (TASK-1921) — Reprocess-from-archive entrypoint / smoke.  TASK-1821
    noted "no reprocess-from-sww code path exists"; this function is the seam
    that a future flow-animation or re-render feature builds on.

    Fetches the .sww from ``s3://<bucket>/<sww_key>`` into a temporary
    directory, then runs the existing ``Make_Geotif`` reader (the same one
    ``post_process_sww`` uses) for ONE quantity and ONE time-step ('max') and
    returns the path to the produced raster.

    Parameters
    ----------
    bucket
        S3 bucket name (matches ``RESULT_S3_BUCKET``).
    sww_key
        Full S3 key of the .sww file, e.g.
        ``cold-archive/601_384_1243/601_384_1243.sww``.
    output_dir
        Directory to write the produced raster(s) into.  When ``None`` a
        temporary directory is created (caller is responsible for cleanup if
        persistence is needed).
    quantity
        ANUGA output quantity to render (default ``"depth"``).
    cell_size
        Raster cell size in metres (default 10.0 — coarse, fast, smoke-only).
    epsg_code
        EPSG integer for the output raster CRS (default 32754 — Merewether
        benchmark projection; override for other domains).

    Returns
    -------
    Path
        Path to the produced ``*_max.tif`` raster.  The file is non-empty and
        readable by rasterio / GDAL.

    Raises
    ------
    ImportError
        If ``boto3`` or ``anuga`` are not installed (lazy via import_optional).
    FileNotFoundError
        If the produced raster is missing after ``Make_Geotif`` completes.
    """
    import tempfile

    boto3 = import_optional("boto3")
    anuga = import_optional("anuga")
    util = anuga.utilities.plot_utils

    # Build a working directory.
    if output_dir is None:
        _tmpdir_obj = tempfile.TemporaryDirectory()
        output_dir = Path(_tmpdir_obj.name)
    else:
        _tmpdir_obj = None
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Derive a local filename from the S3 key.
    sww_filename = sww_key.rsplit("/", 1)[-1]  # e.g. "601_384_1243.sww"
    local_sww = output_dir / sww_filename

    # Fetch the .sww from S3 cold archive.
    s3 = boto3.client("s3")
    logger.info(
        "reprocess_from_archived_sww: fetching s3://%s/%s -> %s",
        bucket, sww_key, local_sww,
    )
    s3.download_file(bucket, sww_key, str(local_sww))

    # Derive run_label from the .sww filename (strip .sww extension).
    run_stem = sww_filename[:-4]  # e.g. "601_384_1243"

    # Re-render ONE quantity at ONE time-step using Make_Geotif.
    logger.info(
        "reprocess_from_archived_sww: running Make_Geotif(quantity=%s, myTimeStep=max)",
        quantity,
    )
    util.Make_Geotif(
        swwFile=str(local_sww),
        output_quantities=[quantity],
        myTimeStep="max",
        CellSize=cell_size,
        lower_left=None,
        upper_right=None,
        EPSG_CODE=epsg_code,
        proj4string=None,
        velocity_extrapolation=True,
        min_allowed_height=defaults.MIN_ALLOWED_HEIGHT_M,
        output_dir=str(output_dir),
        bounding_polygon=None,
        internal_holes=None,
        verbose=False,
        k_nearest_neighbours=defaults.K_NEAREST_NEIGHBOURS,
        creation_options=[],
    )

    # Locate the produced raster.  Make_Geotif writes
    # ``<stem>_<quantity>_max.tif`` into output_dir.
    expected_name = f"{run_stem}_{quantity}_max.tif"
    expected_path = output_dir / expected_name
    if not expected_path.exists():
        # Fallback: glob for any *_max.tif produced in output_dir.
        candidates = list(output_dir.glob(f"*_{quantity}_max.tif"))
        if candidates:
            expected_path = candidates[0]
        else:
            raise FileNotFoundError(
                f"reprocess_from_archived_sww: Make_Geotif did not produce "
                f"'{expected_name}' (or any *_{quantity}_max.tif) in {output_dir}"
            )

    logger.info(
        "reprocess_from_archived_sww: produced raster %s (%d bytes)",
        expected_path, expected_path.stat().st_size,
    )
    return expected_path


def generate_stac(output_directory, run_label, output_quantities, initial_time_iso_string,
                  aws_access_key_id=None, aws_secret_access_key=None, s3_bucket_name=None):
    # Deterministic no-op when required scenario_config inputs are missing.
    # Without this guard, datetime.fromisoformat(None) and the for-loop over
    # output_quantities raise on every legacy run (no initial_time/output_quantities
    # in older packages). Log once so operators can spot the coverage gap.
    if not initial_time_iso_string or not output_quantities:
        logger.info(
            "STAC generation skipped: missing required inputs "
            "(run_label=%s, initial_time_iso_string=%r, output_quantities=%r)",
            run_label, initial_time_iso_string, output_quantities,
        )
        return
    _explicit_creds = aws_access_key_id is not None
    # Fall back to Django settings if params not provided
    if not _explicit_creds:
        if isinstance(settings, dict):
            return  # No Django settings and no explicit creds — silently skip
        aws_access_key_id = getattr(settings, 'AWS_ACCESS_KEY_ID', None)
        aws_secret_access_key = getattr(settings, 'AWS_SECRET_ACCESS_KEY', None)
        s3_bucket_name = getattr(settings, 'ANUGA_S3_STAC_BUCKET_NAME', None)
    if not aws_access_key_id or not aws_secret_access_key or not s3_bucket_name:
        if not _explicit_creds:
            return  # Django settings incomplete — silently skip (matches old behavior)
        raise ValueError("AWS credentials required: pass aws_access_key_id, aws_secret_access_key, and s3_bucket_name")

    boto3 = import_optional("boto3")
    rasterio = import_optional("rasterio")
    pystac = import_optional("pystac")
    Item, Asset, Collection, MediaType = pystac.Item, pystac.Asset, pystac.Collection, pystac.MediaType
    Extent, SpatialExtent, TemporalExtent = pystac.Extent, pystac.SpatialExtent, pystac.TemporalExtent
    CatalogType, Catalog = pystac.CatalogType, pystac.Catalog
    from pystac.stac_io import DefaultStacIO, StacIO

    class S3StacIO(DefaultStacIO):
        def __init__(self):
            self.s3 = boto3.resource(
                's3',
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key
            )
            super().__init__()

        def read_text(self, source, *args, **kwargs) -> str:
            parsed = urlparse(source)
            if parsed.scheme == "s3":
                bucket = parsed.netloc
                key = parsed.path[1:]
                obj = self.s3.Object(bucket, key)
                return obj.get()["Body"].read().decode("utf-8")
            else:
                return super().read_text(source, *args, **kwargs)

        def write_text(self, dest, txt, *args, **kwargs) -> None:
            parsed = urlparse(dest)
            if parsed.scheme == "s3":
                bucket = parsed.netloc
                key = parsed.path[1:]
                self.s3.Object(bucket, key).put(Body=txt, ContentEncoding="utf-8")
            else:
                super().write_text(dest, txt, *args, **kwargs)

    StacIO.set_default(S3StacIO)

    s3_catalog_uri = f"s3://{s3_bucket_name}/{run_label}"
    catalog = Catalog(id=run_label, description=f"{run_label} - {initial_time_iso_string}")
    min_left, min_bottom, max_right, max_top = None, None, None, None
    min_datetime, max_datetime = None, None
    initial_time = datetime.datetime.fromisoformat(initial_time_iso_string)

    for result_type in output_quantities:
        tif_files = glob.glob(f"{output_directory}/{run_label}_{result_type}_*.tif")
        tif_files = [tif_file for tif_file in tif_files if "_max" not in tif_file]
        tif_files.sort(key=lambda f: int(os.path.splitext(f)[0][-6:]))
        items = []
        collection = Collection(
            id=f"{run_label}_{result_type}",
            description="test",
            extent=Extent(
                spatial=SpatialExtent([[-180, -90, 180, 90]]),
                temporal=TemporalExtent([["2028-01-01T00:00:00Z", None]]),
            ),
        )

        for tif_file in tif_files:
            item_name = os.path.basename(tif_file).split('.')[0]
            s3_resource = boto3.resource(
                's3',
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key
            )
            s3_bucket = s3_resource.Bucket(s3_bucket_name)
            key = f"{run_label}/{result_type}/{os.path.basename(tif_file)}"
            with open(tif_file, 'rb') as data:
                s3_bucket.upload_fileobj(data, key)
            s3_tif_url = f"https://{s3_bucket_name}.s3.us-west-2.amazonaws.com/{key}"
            model_time_sec = int(tif_file[-10:-4])
            time_elapsed = initial_time + datetime.timedelta(seconds=model_time_sec)
            with rasterio.open(tif_file) as dataset:
                bbox = dataset.bounds
            item = Item(
                id=item_name,
                geometry={},
                bbox=[bbox.left, bbox.bottom, bbox.right, bbox.top],
                datetime=time_elapsed,
                properties={}
            )
            asset = Asset(
                href=s3_tif_url,
                media_type=MediaType.GEOTIFF
            )
            item.add_asset(key='data', asset=asset)
            items.append(item)
            collection.add_item(item)

            if min_left is None or bbox.left < min_left:
                min_left = bbox.left
            if min_bottom is None or bbox.bottom < min_bottom:
                min_bottom = bbox.bottom
            if max_right is None or bbox.right > max_right:
                max_right = bbox.right
            if max_top is None or bbox.top > max_top:
                max_top = bbox.top
            if min_datetime is None or time_elapsed < min_datetime:
                min_datetime = time_elapsed
            if max_datetime is None or time_elapsed > max_datetime:
                max_datetime = time_elapsed
        collection.extent = Extent(
            spatial=SpatialExtent([min_left, min_bottom, max_right, max_top]),
            temporal=TemporalExtent([[min_datetime, max_datetime]])
        )
        catalog.add_child(collection)

    catalog.extent = Extent(
        spatial=SpatialExtent([min_left, min_bottom, max_right, max_top]),
        temporal=TemporalExtent([[min_datetime, max_datetime]])
    )

    catalog.normalize_and_save(
        root_href=s3_catalog_uri,
        catalog_type=CatalogType.SELF_CONTAINED
    )
