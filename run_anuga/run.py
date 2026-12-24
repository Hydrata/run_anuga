import logging
import os
import signal
import sys
import time
import traceback

from run_anuga import defaults, phase_tracker
from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter
from run_anuga.callbacks import NullCallback
from run_anuga.culverts import CulvertBuildError, MeshView, prepare_culverts
from run_anuga.culverts.features import MPI_REFUSAL_MESSAGE
from run_anuga.diagnostics import (
    SimulationMonitor,
    collect_flow_scalars,
    finalize_monitor_safely,
)
from run_anuga.elevation_sampling import (
    coverage_index_path,
    elevation_sampling_method,
    seat_elevation_by_method,
)
from run_anuga.flow_algorithm import resolve_flow_algorithm
from run_anuga.model_time import model_datetime_iso
from run_anuga.peaks import attach_peak_operator
from run_anuga.rain_check import run_rain_check
from run_anuga.run_utils import (
    RunContext,
    apply_inflows_to_domain,
    apply_negative_depth_protection,
    apply_raised_elevation_correction,
    assert_raster_has_no_nodata_inside_boundary,
    build_time_boundary_function,
    compute_mesh_qa,  # W3 (TASK-1923)
    compute_yieldstep,
    create_anuga_mesh,
    extract_boundary_condition_types,
    make_frictions,
    make_raised_elevation_pairs,
    post_process_sww,
    setup_input_data,
    setup_logger,
)

try:
    from celery.utils.log import get_task_logger
    logger = get_task_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

# Stamp anuga_core's mname/lnum record fields so run_anuga logs format cleanly
# when they propagate to anuga's root %(mname)s formatter (TASK-1276).
install_mname_filter(logger)

# celery's get_task_logger returns a logger with no stdout handler outside a
# celery worker (which is the case in the Batch container), so logger.error()
# in the rank-0 broad-except would otherwise be silently dropped from
# CloudWatch. Idempotent: skip if any caller already attached one.
if not any(
    isinstance(h, logging.StreamHandler) and getattr(h, 'stream', None) is sys.stderr
    for h in logger.handlers
):
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    logger.addHandler(_stderr_handler)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)


# SIGALRM watchdog around MPI_Finalize — defends against the libmpi
# ompi_mpi_finalize → usleep busy-loop wedge observed in run 27593 forensics.
def _finalize_with_timeout(finalize, timeout_seconds=None):
    if timeout_seconds is None:
        timeout_seconds = int(os.environ.get('RUN_ANUGA_FINALIZE_TIMEOUT_SECONDS', '30'))

    def _on_timeout(signum, frame):
        raise TimeoutError(f"MPI_Finalize exceeded {timeout_seconds}s")

    previous_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.alarm(timeout_seconds)
    try:
        finalize()
    except TimeoutError:
        logger.warning(
            f"MPI_Finalize hung after {timeout_seconds}s and was abandoned; "
            "the run is otherwise complete and the OS will reclaim MPI state on process exit."
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


# TASK-2197 (epic 2190 W4.1) — multiprocessor-mode vocabulary. Mode 2 = GPU
# offload; mode 1 = OpenMP (CPU). Named constants (were magic 1/2 literals).
_MULTIPROCESSOR_OPENMP = 1
_MULTIPROCESSOR_GPU = 2


def make_default_boundary_maps(anuga, domain):
    """Boundary objects keyed by every tag a Hydrata mesh can carry.

    TASK-3590: Reflective building holes are tagged ``'reflective'`` (lowercase)
    by run_utils.make_interior_holes_and_tags, while external boundary features
    use the capitalised ``'Reflective'``. Both bind to a Reflective_boundary;
    without the lowercase key every run with a Reflective building died at
    set_boundary with KeyError: 'reflective'.
    """
    return {
        'exterior': anuga.Dirichlet_boundary([0, 0, 0]),
        'interior': anuga.Reflective_boundary(domain),
        'Dirichlet': anuga.Dirichlet_boundary([0, 0, 0]),
        'Reflective': anuga.Reflective_boundary(domain),
        'reflective': anuga.Reflective_boundary(domain),
        'Transmissive': anuga.Transmissive_boundary(domain),
        'ghost': None
    }


def bind_boundary_tags(tags, boundary_maps):
    """Map each mesh boundary tag to its boundary object; name any unknown tag."""
    tags = list(tags)
    unknown = sorted({tag for tag in tags if tag not in boundary_maps})
    if unknown:
        raise ValueError(
            f"mesh boundary tag(s) {unknown} have no boundary condition; "
            f"known tags: {sorted(boundary_maps)}"
        )
    return {tag: boundary_maps[tag] for tag in tags}


def _resolve_multiprocessor_mode(input_data):
    """Resolve multiprocessor_mode: env OVERRIDES scenario.json (TASK-2197).

    ``RUN_ANUGA_MULTIPROCESSOR_MODE`` is how the dispatcher
    (``gn_anuga.services.resolve_target_dispatch``) drives mode=2 for the
    ``batch-gpu-a10g`` compute target — via a container-override env var, so
    the (immutable) scenario package never has to be mutated per-target.
    ``scenario_config['multiprocessor_mode']`` remains the fallback for an
    ad-hoc / non-dispatcher-driven run (e.g. a local GPU benchmark).

    A present-but-invalid env value logs a warning and falls through to the
    scenario_config source (same precedence as "env absent"); an absent/blank
    env is silently treated as absent. Both sources apply the TASK-1954-review
    falsy-mode->1 coercion (5d5328f): ``'0' or 1`` would otherwise stay the
    truthy string ``'0'`` and yield mode 0 — coercing to ``int`` FIRST then
    ``or 1`` fixes that.
    """
    env_raw = os.environ.get('RUN_ANUGA_MULTIPROCESSOR_MODE', '').strip()
    if env_raw:
        try:
            return int(env_raw) or _MULTIPROCESSOR_OPENMP
        except (TypeError, ValueError):
            logger.warning(
                "run_sim: invalid RUN_ANUGA_MULTIPROCESSOR_MODE=%r; "
                "falling back to scenario_config", env_raw,
            )
    try:
        return int(
            input_data['scenario_config'].get('multiprocessor_mode', _MULTIPROCESSOR_OPENMP)
        ) or _MULTIPROCESSOR_OPENMP
    except (TypeError, ValueError):
        logger.warning(
            "run_sim: invalid multiprocessor_mode in scenario_config; defaulting to 1"
        )
        return _MULTIPROCESSOR_OPENMP


def _get_module_offload_probe():
    """The process-wide offload probe. Upstream anuga develop exports
    ``gpu_offload_enabled`` at package level (anuga/__init__.py); the fork
    predates it. Returns the callable, or None on engines without it.
    Separate helper so tests can monkeypatch it hermetically."""
    try:
        from anuga import gpu_offload_enabled
    except Exception:
        return None
    return gpu_offload_enabled


def _assert_gpu_engaged(domain, requested_mode):
    """FAIL the run if mode 2 (GPU) was requested but did not actually engage
    (TASK-2197, epic 2190 W4.1; signal set corrected by the W4 adversarial
    review P0, originally verified against upstream anuga develop@57a64abf —
    the engine the GPU image baked at the time. TASK-2652 merged that upstream
    develop lineage into Hydrata/anuga_core@main (merge commit 7f1a4847df34cd
    2527101d4e10dbbf0b81668e23) and repointed the GPU build path onto the
    fork; the GPU image now bakes from the fork, not upstream directly. A
    fresh re-verification of this contract against the merged HEAD is a
    TASK-2652/epic-2635 W5 runbook gate step (AC15) — the LOGIC below is
    unchanged, only this docstring's stale premises are corrected here).

    Two DISTINCT fallbacks must both fail the run:

    * MODE fallback — the engine downgraded mode 2 to mode 1 ('legacy'):
      upstream does this under MPI without an MPI-enabled gpu_ext build; the
      fork does it (via a ``set_multiprocessor_mode`` exception that run_sim
      catches) when cupy/GPU is missing. Caught by the mode-retention check.
    * OFFLOAD fallback — upstream develop >= 9c409229 KEEPS
      ``multiprocessor_mode=2`` when 'unified' resolves to CPU-multicore
      (offload unsupported / disabled / no device): mode retention reads 2 on
      a run that never touches the GPU. Caught only by the offload signals:
      ``domain.gpu_offload_active`` (stamped at gpu-interface init from the
      process-wide state), a per-domain ``gpu_offload_enabled()`` method if
      an engine variant exposes one, or the package-level
      ``anuga.gpu_offload_enabled()`` (upstream exports it; POST-TASK-2652 the
      fork exports it too — the merge landed it in ``anuga/__init__.py``,
      superseding the earlier "the fork does not" premise this docstring
      carried before the merge). The package probe is consulted only when the
      domain exposes no offload signal (e.g. upstream's CUDA/CuPy interface
      path never stamps ``gpu_offload_active``).

    Every signal the engine exposes must AGREE; any exposed signal reporting
    "not engaged" fails the run. An engine exposing NO signal at all fails
    closed. An engine exposing only the mode signal (the fork) passes on
    retention alone — pre-offload-selector engines have no silent CPU-mode-2:
    their mode 2 IS the GPU path, and their GPU-unavailable path drops the
    mode (caught above).

    No-op when ``requested_mode`` is not 2 — a CPU image has no GPU probe at
    all, so this must never be reached (let alone raise) on the CPU path.
    """
    if requested_mode != _MULTIPROCESSOR_GPU:
        return

    failures = []
    checked = []

    # Mode retention — catches both engines' mode-1 fallbacks.
    getter = getattr(domain, 'get_multiprocessor_mode', None)
    actual_mode = getter() if callable(getter) else getattr(domain, 'multiprocessor_mode', None)
    if actual_mode is not None:
        checked.append(f"multiprocessor_mode={actual_mode!r}")
        if actual_mode != _MULTIPROCESSOR_GPU:
            failures.append(
                f"the engine's active multiprocessor_mode is {actual_mode!r} "
                "— GPU offload did not engage (silent CPU fallback)"
            )

    # Per-domain resolved offload state (upstream: stamped at gpu-interface
    # init from the process-wide gpu_offload_enabled()).
    offload_checked = False
    active = getattr(domain, 'gpu_offload_active', None)
    if active is not None:
        offload_checked = True
        checked.append(f"gpu_offload_active={bool(active)!r}")
        if not active:
            failures.append(
                "domain.gpu_offload_active is False — 'unified' is running "
                "CPU-multicore with no GPU offload"
            )

    # Per-domain probe method, if an engine variant exposes one.
    probe = getattr(domain, 'gpu_offload_enabled', None)
    if callable(probe):
        offload_checked = True
        try:
            engaged = bool(probe())
        except Exception as exc:
            failures.append(f"gpu_offload_enabled() raised: {exc!r}")
        else:
            checked.append(f"domain.gpu_offload_enabled()={engaged!r}")
            if not engaged:
                failures.append("gpu_offload_enabled() reports False")

    # Package-level probe — only when the domain exposed no offload signal.
    if not offload_checked:
        module_probe = _get_module_offload_probe()
        if callable(module_probe):
            try:
                engaged = bool(module_probe())
            except Exception as exc:
                failures.append(f"anuga.gpu_offload_enabled() raised: {exc!r}")
            else:
                checked.append(f"anuga.gpu_offload_enabled()={engaged!r}")
                if not engaged:
                    failures.append(
                        "anuga.gpu_offload_enabled() reports False — "
                        "process-wide GPU offload is off (unsupported build, "
                        "no device, or disabled at launch)"
                    )

    if failures:
        raise RuntimeError(
            f"GPU offload requested (mode={_MULTIPROCESSOR_GPU}) but did not "
            f"engage: {'; '.join(failures)} — refusing to run silently in "
            "CPU mode."
        )

    if not checked:
        raise RuntimeError(
            f"GPU offload requested (mode={_MULTIPROCESSOR_GPU}) but the "
            "engine exposes no gpu_offload_enabled()/gpu_offload_active/"
            "multiprocessor_mode signal to verify it — refusing to run "
            "unverified."
        )

    logger.info("run_sim: GPU engagement verified via %s", ", ".join(checked))


def _capture_gpu_model():
    """Best-effort GPU model string (TASK-2197) — NVML (pynvml) first, then
    the ``nvidia-smi`` CLI. Import/getattr-defensive; NEVER raises. Runs on
    every mode-2 request, so a probe failure here must degrade to ``None``,
    not become a second failure mode alongside :func:`_assert_gpu_engaged`.
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            return name.decode() if isinstance(name, bytes) else name
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            name = result.stdout.strip().splitlines()[0].strip()
            return name or None
    except Exception:
        pass
    return None


def run_sim(package_dir, username=None, password=None, batch_number=1, checkpoint_time=None, callback=None,
            telemetry_client=None):
    # Lazy imports — these are only needed when actually running a simulation.
    anuga = import_optional("anuga")
    pickle = import_optional("dill")
    psutil = import_optional("psutil")
    from anuga import Inlet_operator, barrier, distribute, finalize
    from anuga.operators.rate_operators import Polygonal_rate_operator
    from anuga.utilities import quantity_setting_functions as qs

    # Clear any phase/mesh-feature state from a prior run on this process — a
    # localhost celery-anuga worker is long-lived and reused (TASK-1910).
    phase_tracker.reset()

    run_args = RunContext(package_dir, username, password)
    input_data = setup_input_data(package_dir)
    run_args.scenario_config = input_data['scenario_config']
    culvert_results, culvert_coupler = [], None  # TASK-3642: set only when the package has culverts

    # TASK-2681 (epic 2662 W4.1): the token-gated HydrataCallback
    # auto-construction that used to sit here is GONE with the /log/ +
    # /progress/ routes it POSTed to. run_and_report builds the ONE web
    # reporter (TelemetryCallback) at its single explicit site and passes it
    # in; a caller with no callback runs silent, which is honest.
    callback = callback or NullCallback()
    # TASK-2672: the events client (when run_and_report armed one, rank 0
    # only) is threaded through EXPLICITLY so setup_logger can ship log lines
    # as typed `log` events — no attribute-sniffing on the callback that a
    # wrapper could shadow (the W0.1 lesson).
    logger = setup_logger(input_data, username, password, batch_number,
                          telemetry_client=telemetry_client)
    logger.info(f"run_sim started with {batch_number=}")
    domain = None
    overall = None
    skip_initial_step = False
    memory_usage_logs = list()
    duration = input_data['scenario_config'].get('duration')
    start = '1/1/1970'
    batch_number = int(batch_number)
    model_start = input_data['scenario_config'].get('model_start')
    if model_start:
        start = model_start
    try:
        # TASK-4357: refuse an unknown scenario elevation_sampling before any mesh or DEM work.
        elevation_sampling = elevation_sampling_method(input_data['scenario_config'])
        logger.info(f"elevation sampling: {elevation_sampling}")
        # TASK-4351: the scenario's solver; an unknown value stops the run before the mesh.
        flow_algorithm = resolve_flow_algorithm(input_data)
        logger.info(f"flow algorithm: {flow_algorithm}")
        domain_name = input_data['run_label']
        checkpoint_directory = input_data['checkpoint_directory']
        if batch_number > 1:
            # TASK-3693 (operator AC0 15-10-26 = REFUSE): the culvert coupler and its
            # SWMM state are not in the ANUGA checkpoint, so a resumed batch would run
            # with no coupler and leave batch 1's culverts/metrics.json stale. Refuse
            # before the checkpoint is read or any evolve step runs.
            if input_data.get('culverts'):
                raise CulvertBuildError(
                    "Cannot build the culverts: culverts are not supported on checkpoint "
                    "resume; rerun this scenario from the start."
                )
            logger.info("Building domain...")
            # TASK-3739: ANUGA names a single-process checkpoint after the domain itself
            # (anuga/shallow_water/checkpoint.py); only MPI ranks add _P<n>_<id>. This was
            # None on one process, so every single-process resume died in os.path.join.
            sub_domain_name = domain_name
            if anuga.numprocs > 1:
                sub_domain_name = domain_name + "_P{}_{}".format(anuga.numprocs, anuga.myid)
            pickle_name = (os.path.join(checkpoint_directory, sub_domain_name) + "_" + str(checkpoint_time) + ".pickle")
            try:
                domain = pickle.load(open(pickle_name, "rb"))
                logger.info(f"{pickle_name=}")
                success = True
            except Exception:
                success = False
            for attempt in range(5):
                logger.info(f"overall attempt: {attempt}")
                overall = success
                for cpu in range(anuga.numprocs):
                    if cpu != anuga.myid:
                        anuga.send(success, cpu)
                        if attempt > 1:
                            logger.info(f"cpu sent: {cpu}, {success}")
                for cpu in range(anuga.numprocs):
                    if cpu != anuga.myid:
                        result = anuga.receive(cpu)
                        if isinstance(result, tuple):  # If result is a tuple, then it is (buffer, rs)
                            buffer, rs = result
                        else:  # If result is not a tuple, then it is just buffer
                            buffer = result
                            rs = None  # Or some other default value, as per your requirement
                        if attempt > 1:
                            logger.info(f"cpu receive: {cpu}: {buffer}, {rs}, attempt: {attempt}")
                        overall = overall & buffer
                logger.info(f"{overall=}")
                time.sleep(10)
                if overall:
                    break
            domain.set_evolve_starttime(checkpoint_time)
            barrier()
            if not overall:
                raise Exception(f"Unable to open checkpoint file: {pickle_name}")
            domain.last_walltime = time.time()
            # skip_initial_step = True
            domain.communication_time = 0.0
            domain.communication_reduce_time = 0.0
            domain.communication_broadcast_time = 0.0
            # TASK-4351: never set_flow_algorithm on a restored domain (it would reset the
            # CFL, beta and ADER state the checkpoint carries); refuse a mismatch instead.
            restored_algorithm = domain.get_flow_algorithm()
            if restored_algorithm != flow_algorithm:
                raise ValueError(
                    f"Cannot resume: the checkpoint was written under flow algorithm "
                    f"{restored_algorithm} but this scenario asks for {flow_algorithm}; "
                    "rerun this scenario from the start."
                )
            logger.info('load_checkpoint_file succeeded. Checkpoint domain set.')
        elif anuga.myid == 0:
            logger.info("Building domain...")
            logger.info('No checkpoint file found. Starting new Simulation')
            callback.on_status('building mesh')
            # Sub-phase attribution (TASK-1910): tag the mesh-GENERATION window so
            # the resource sampler attributes its peak RSS to 'mesh-gen' (run 1260
            # / 8.16M tri OOM'd HERE). create_anuga_mesh returns the mesh; capture
            # the triangle count as a corpus feature joining peak memory to size.
            with phase_tracker.phase(phase_tracker.PHASE_MESH_GEN):
                if not os.path.isfile(input_data['mesh_filepath']):
                    _, anuga_mesh = create_anuga_mesh(input_data)
                    try:
                        # W3 (TASK-1923): route compute_mesh_qa shape + area metrics
                        # into the features bag so the corpus joins peak memory to
                        # mesh quality. compute_mesh_qa is numpy-only, no ANUGA import.
                        qa = compute_mesh_qa(anuga_mesh)
                        phase_tracker.set_mesh_features(
                            mesh_triangle_count=qa['triangle_count'],
                            mesh_node_count=qa['node_count'],
                            min_triangle_area=qa['min_triangle_area'],
                            area_histogram=qa['area_histogram'],
                            min_angle_deg=qa['min_angle_deg'],
                            sliver_count=qa['sliver_count'],
                            aspect_ratio_max=qa['aspect_ratio_max'],
                        )
                    except Exception:
                        logger.warning("could not record mesh-size features", exc_info=True)
                domain = anuga.Domain(
                    mesh_filename=input_data['mesh_filepath'],
                    use_cache=False,
                    verbose=False,
                )
            # TASK-3638 (epic 3585): place each culvert on the BUILT mesh (both the
            # fresh-mesh and the pre-built-mesh paths reach here): D15 exchange
            # regions, the length / >= 4-triangle build checks (CulvertBuildError
            # fails the run before any paid compute), the coarse-mesh warning,
            # and culverts/metrics.json in the output directory.
            if input_data.get('culverts'):
                if anuga.numprocs > 1:
                    # The SWMM coupler runs on one process (TASK-3642); fail before any paid compute.
                    raise CulvertBuildError(MPI_REFUSAL_MESSAGE)
                culvert_results = prepare_culverts(input_data, MeshView.from_domain(domain), log=logger)
            # Fallback feature source for the pre-existing-mesh path (a checkpoint
            # rebuild reuses the .msh, so create_anuga_mesh is skipped): read the
            # element count straight off the built Domain's mesh.
            try:
                if not phase_tracker.get_mesh_features().get("mesh_triangle_count"):
                    phase_tracker.set_mesh_features(
                        mesh_triangle_count=int(domain.mesh.number_of_triangles),
                    )
            except Exception:
                logger.debug("domain.mesh.number_of_triangles unavailable", exc_info=True)
            # PRE-FLIGHT (TASK-1138): surface nodata-under-mesh as a clear,
            # actionable error here rather than as an opaque exception deep
            # inside the seating. nan_treatment stays 'exception' — we never
            # silently fabricate bed elevation.
            # Sub-phase attribution (TASK-1910): the elevation raster read window.
            # The pre-flight and the seating each read the full DEM band (a named
            # build-phase OOM consumer), so the sampler attributes its peak here.
            # TASK-2186: each triangle's bed is the area-weighted mean of the DEM
            # cells its footprint covers (not the one cell under its centroid),
            # through a coverage index persisted beside the mesh and streamed in
            # blocks; see run_anuga/elevation_sampling.py. TASK-4357: the scenario's
            # elevation_sampling 'centroid' restores the one-cell read instead.
            with phase_tracker.phase(phase_tracker.PHASE_RASTER_READ):
                assert_raster_has_no_nodata_inside_boundary(
                    input_data['elevation_filename'],
                    input_data['boundary_polygon'],
                    quantity_name='elevation',
                )
                seat_elevation_by_method(
                    domain,
                    elevation_sampling,
                    input_data['elevation_filename'],
                    coverage_index_path(input_data['mesh_filepath']),
                )

            # TASK-1299: post-mesh Raised building elevation correction.
            # Apply per-building height additions AFTER the base DEM is seated.
            # Only buildings with method='Raised' are modified; Reflective and
            # Mannings are untouched (Reflective is a mesh void; Mannings is friction).
            # This replaces the old universal +5m gdal_rasterize burn (removed in 1270).
            raised_pairs = make_raised_elevation_pairs(input_data)
            if raised_pairs:
                logger.critical(f"Applying raised elevation for {len(raised_pairs)} Raised building(s)")
                try:
                    # TASK-2149 F1: seat Raised heights via ABSOLUTE centroids so the
                    # point-in-polygon test matches the absolute-UTM Raised polygons
                    # regardless of the mesh geo_reference offset (previously absolute=False
                    # silently dropped every Raised building on any local-offset mesh).
                    applied = apply_raised_elevation_correction(domain, raised_pairs)
                    logger.critical(f"Raised elevation applied for {applied}/{len(raised_pairs)} building(s)")
                except Exception as e:
                    logger.error(f"Failed to apply raised elevation: {e} — continuing without Raised correction")

            if input_data['scenario_config'].get('store_mesh'):
                if getattr(domain, "dump_shapefile", None):
                    shapefile_name = f"{input_data['output_directory']}/{input_data['scenario_config'].get('run_id')}_{input_data['scenario_config'].get('id')}_{input_data['scenario_config'].get('project')}_mesh"
                    logger.info(f"mesh shapefile: {shapefile_name}")
                    domain.dump_shapefile(
                        shapefile_name=shapefile_name,
                        epsg_code=input_data['scenario_config'].get('epsg')
                    )
            frictions = make_frictions(input_data)
            # PRE-FLIGHT (TASK-1138): only a friction RASTER is nodata-checkable.
            # make_frictions (TASK-1259) returns a list that merges the optional
            # ['Extent', raster] pair with any per-building Manning's-n polygon
            # patches; the next() below extracts the raster pair (if present) to
            # nodata-check it. composite_quantity_setting_function below uses
            # anuga's default nan_treatment='exception'.
            friction_raster_pair = next(
                (pair for pair in frictions
                 if len(pair) == 2 and pair[0] == 'Extent'),
                None,
            )
            # Sub-phase attribution (TASK-1910): the friction raster read window
            # (same full-raster pull as elevation). Disjoint from the elevation
            # window above — the sampler max-accumulates both into 'raster-read'.
            with phase_tracker.phase(phase_tracker.PHASE_RASTER_READ):
                if friction_raster_pair is not None:
                    assert_raster_has_no_nodata_inside_boundary(
                        friction_raster_pair[1],
                        input_data['boundary_polygon'],
                        quantity_name='friction',
                    )
                friction_function = qs.composite_quantity_setting_function(
                    frictions,
                    domain
                )
                domain.set_quantity('friction', friction_function, verbose=False)
            domain.set_quantity('stage', 0.0, verbose=False)

            # TASK-2226 — defense-in-depth for the run-1283 negative-inlet-volume
            # class. Re-run ANUGA's own protection on the whole rank-0 domain,
            # AFTER the Raised-building correction + stage=0.0 init and BEFORE
            # distribute(), so the PARALLEL Parallel_Inlet_operator never asserts
            # on a negative inlet volume at the first evolve step (the serial path
            # already got this for free from evolve). Idempotent with evolve's own
            # protect; wrapped so a protection failure never introduces a NEW way
            # to kill a run that would otherwise proceed (evolve still protects).
            try:
                if apply_negative_depth_protection(domain):
                    logger.info(
                        "Applied pre-distribute negative-depth protection "
                        "(run-1283 defense-in-depth, TASK-2226)"
                    )
            except Exception as e:
                logger.error(
                    f"pre-distribute negative-depth protection skipped: {e} "
                    "— continuing (evolve will still protect on the first step)"
                )
            # TASK-4351: before set_minimum_storable_height, distribute and the multiprocessor
            # mode. It resets CFL, beta, minimum_allowed_height and optimise_dry_cells;
            # optimise_dry_cells is re-set after distribute below. distribute copies the
            # algorithm to every rank.
            domain.set_flow_algorithm(flow_algorithm)
            domain.set_name(input_data['run_label'])
            domain.set_datadir(input_data['output_directory'])
            domain.set_minimum_storable_height(defaults.MINIMUM_STORABLE_HEIGHT_M)
            callback.on_status('created mesh')
            logger.info(domain.mesh.statistics())
        else:
            domain = None
        if batch_number == 1:
            barrier()
            # Sub-phase attribution (TASK-1910): distribute() partitions the mesh
            # on rank 0 then scatters sub-domains to the worker ranks — the named
            # build-phase OOM consumer that killed run 1253 (4.35M tri). Tagged as
            # 'distribute' (the partition step lives inside distribute() in
            # anuga_core, which is out of scope to split finer here).
            with phase_tracker.phase(phase_tracker.PHASE_DISTRIBUTE):
                domain = distribute(domain, verbose=True)
                # Skip flux reconstruction for dry cells — free speedup, no
                # accuracy impact (ported from run_anuga main, dfc6fa4/58c5604).
                domain.optimise_dry_cells = True

            # Inflow.make_file() resolved each feature's `data` via
            # FeatureDataMixin (TASK-820). Per-feature shapes (None / list /
            # float) are handled inside apply_inflows_to_domain, which is
            # unit-tested at tests/unit/test_run_anuga/test_apply_inflows.py.
            apply_inflows_to_domain(
                input_data=input_data,
                domain=domain,
                start=start,
                duration=duration,
                Polygonal_rate_operator=Polygonal_rate_operator,
                Inlet_operator=Inlet_operator,
                defaults_module=defaults,
            )
            # TASK-3642 (epic 3585): attach the SWMM culvert coupler (anuga_drainage,
            # design 1) after distribute() and the inflow operators. Serial only
            # (guarded above); no culvert layer -> nothing attached, no metrics.
            if culvert_results:
                from run_anuga.culverts.operator import attach_culvert_coupler
                culvert_coupler = attach_culvert_coupler(
                    domain, culvert_results, input_data['output_directory'], duration, log=logger)
        default_boundary_maps = make_default_boundary_maps(anuga, domain)
        # Build a 'Time' boundary entry only when at least one external
        # boundary feature carries boundary='Time'. The per-feature `data`
        # has already been resolved server-side by Boundary.make_file —
        # it arrives here as either a numeric stage value (constant case)
        # or a list of {timestamp, value} dicts (TimeSeries case).
        time_boundary_features = [
            f for f in (input_data.get('boundary', {}).get('features') or [])
            if (f.get('properties') or {}).get('location') == 'External'
            and (f.get('properties') or {}).get('boundary') == 'Time'
        ]
        if time_boundary_features:
            time_function = build_time_boundary_function(
                time_boundary_features, defaults
            )
            default_boundary_maps['Time'] = anuga.Time_boundary(
                domain=domain, function=time_function,
            )
        domain.set_boundary(
            bind_boundary_tags(domain.boundary.values(), default_boundary_maps)
        )
        _multiprocessor_mode = _resolve_multiprocessor_mode(input_data)

        # TASK-3772 (epic 3585, D38/D39): the engine's per-step max operator,
        # on every rank, fresh or resumed (an operator restored from a
        # checkpoint is re-used). Its max_*_c centroid arrays ride the SWW and
        # sww_merge; post_process_sww builds the *_max.tif rasters and the
        # playback envelopes from them. RUN_ANUGA_TRUE_PEAKS=0 switches it off.
        attach_peak_operator(domain, _multiprocessor_mode, log=logger)

        # TASK-1954 (epic 1952): GPU-mode flag — read multiprocessor_mode from
        # scenario.json (default 1 = OpenMP, preserves today's behaviour exactly).
        # Called AFTER set_boundary (ordering constraint: boundaries must be set
        # before the solver mode is configured) and BEFORE evolve.
        # Mode 2 = GPU offload via NVIDIA HPC SDK (nvc -mp=gpu); mode 1 = OpenMP.
        # ScenarioConfig allows extra fields (model_config extra=allow) so
        # multiprocessor_mode passes through unvalidated when absent.
        # TASK-2197 (epic 2190 W4.1): env now beats scenario.json (see
        # _resolve_multiprocessor_mode) — the package stays immutable.
        try:
            domain.set_multiprocessor_mode(_multiprocessor_mode)
            logger.info("run_sim: multiprocessor_mode=%s", _multiprocessor_mode)
        except Exception:
            logger.warning(
                "run_sim: set_multiprocessor_mode(%s) failed; continuing",
                _multiprocessor_mode, exc_info=True,
            )
        # TASK-2197 — a mode-2 request that did not actually engage GPU
        # offload now FAILS the run (was silent). No-op for mode 1.
        _assert_gpu_engaged(domain, _multiprocessor_mode)
        # TASK-2197 — capture the actual mode + (best-effort) GPU model into
        # the resource-summary feature bag alongside mesh_triangle_count etc,
        # so BatchJobResourceRecord carries per-run hardware proof.
        # AdminRunResourceRecordSerializer.get_mode/get_gpu_model already read
        # raw['features'] (TASK-2195) — this is the write side. gpu_model is
        # omitted entirely (never a fabricated None) on the CPU path.
        _gpu_features = {
            'mode': 'gpu' if _multiprocessor_mode == _MULTIPROCESSOR_GPU else 'cpu',
        }
        if _multiprocessor_mode == _MULTIPROCESSOR_GPU:
            _gpu_model = _capture_gpu_model()
            if _gpu_model:
                _gpu_features['gpu_model'] = _gpu_model
            # Per-domain resolved offload state (upstream engines stamp it at
            # gpu-interface init) — the carrier's hardware proof reads this
            # alongside gpu_model. bool() cast: never a numpy/engine type in
            # the summary JSON (the 2033 telemetry lesson). Omitted (not
            # fabricated) when the engine doesn't expose it.
            _offload_active = getattr(domain, 'gpu_offload_active', None)
            if _offload_active is not None:
                _gpu_features['gpu_offload_active'] = bool(_offload_active)
        phase_tracker.set_mesh_features(**_gpu_features)

        # W3 (TASK-1923): record BC types + scenario denorms AFTER set_boundary
        # so domain.boundary reflects the actual tags used for this run.
        # W3 (TASK-1927): also stamp experiment_tag from ANUGA_EXPERIMENT_TAG env
        # (injected by _dispatch_batch when run.experiment_tag is set). Absent for
        # ad-hoc runs; the corpus export will see None for those rows.
        try:
            bc_types = extract_boundary_condition_types(domain)
            sc = input_data.get('scenario_config') or {}
            _exp_tag = os.environ.get('ANUGA_EXPERIMENT_TAG') or None
            phase_tracker.set_mesh_features(
                boundary_condition_types=bc_types,
                resolution=sc.get('resolution'),
                duration=duration,
                experiment_tag=_exp_tag,
            )
        except Exception:
            logger.warning("could not record BC/scenario features", exc_info=True)

        # W3 (TASK-1924): emit an early PARTIAL resource_summary now that all
        # mesh features are stamped but before the long evolve loop begins.
        # An evolve crash (OOM mid-run) will still leave a ledger row with mesh
        # features. The final run-end report_resource_summary supersedes this.
        try:
            callback.on_mesh_features_ready()
        except Exception:
            logger.warning("on_mesh_features_ready failed; suppressed", exc_info=True)

        yieldstep = compute_yieldstep(duration)
        checkpoint_directory = input_data['checkpoint_directory']
        # W2 (TASK-1919) — Disable checkpoint WRITING on the Batch/no-resume path.
        # TASK-1048 confirmed there is no checkpoint-resume on AWS Batch (spot loss
        # accepted); the pickles are pure scratch, filling the root volume linearly
        # at checkpoint_step=1 (one full-domain pickle per rank per yieldstep).
        # On Batch (AWS_BATCH_JOB_ID present) disable writing entirely.
        # Explicit override env RUN_ANUGA_CHECKPOINTS={"on","off"} lets operators
        # force either way and makes the behaviour unit-testable.
        _ckpt_env = os.environ.get("RUN_ANUGA_CHECKPOINTS", "").strip().lower()
        _on_batch = bool(os.environ.get("AWS_BATCH_JOB_ID"))
        if _ckpt_env == "on":
            _enable_checkpoints = True
        elif _ckpt_env == "off":
            _enable_checkpoints = False
        else:
            # Default: OFF on Batch, ON locally.
            _enable_checkpoints = not _on_batch
        if _enable_checkpoints:
            logger.info("run_sim: checkpointing ENABLED (checkpoint_dir=%s)", checkpoint_directory)
        else:
            logger.info(
                "run_sim: checkpointing DISABLED on %s path (RUN_ANUGA_CHECKPOINTS=%r)",
                "Batch" if _on_batch else "forced-off",
                _ckpt_env or "(default)",
            )
        domain.set_checkpointing(
            checkpoint=_enable_checkpoints,
            checkpoint_dir=checkpoint_directory,
            checkpoint_step=1,
        )
        barrier()
        # Per-yieldstep diagnostics + run summary (ported from run_anuga main,
        # 58c5604). Rank 0 owns the monitor: it computes stability/flow metrics
        # from its sub-domain and writes run_diagnostics_N.csv + run_summary_N.json.
        # The run_summary's outcome/stability fields are the Merewether e2e's
        # correctness backstop. Domain time is relative (0…duration) on this
        # branch (no set_starttime), so record() takes t directly.
        monitor = None
        if anuga.myid == 0:
            monitor = SimulationMonitor(
                domain,
                input_data['output_directory'],
                batch_number,
                yieldstep,
                duration_s=duration,
                run_label=input_data['run_label'],
                scenario_config=input_data['scenario_config'],
                # TASK-4316: every tag in the scenario (rank 0's partition may
                # not touch them all); a boundary_fed class names the open ones.
                boundary_tags=list(input_data.get('boundary_tags') or {}) or None,
                elevation_sampling=elevation_sampling,  # TASK-4357
                cfl=domain.get_cfl(),  # TASK-4351: 0.9 is wrong for DE1/DE_ader2 (1.0)
            )
        # `start` is the per-tick wall-clock reference reset every iteration.
        # (The old `simulation_start` ETA anchor is gone — see D7 note below.)
        start = time.time()
        # Sub-phase attribution (TASK-1910): the timestepping solver loop. Set
        # (not context-managed) because the loop is the last build phase before
        # post-processing; the phase is cleared after the trailing barrier below.
        phase_tracker.set_phase(phase_tracker.PHASE_EVOLVE)
        for t in domain.evolve(yieldstep=yieldstep, finaltime=duration, skip_initial_step=skip_initial_step):
            # TASK-2675 — honest MPI diagnostics: the flow scalars are
            # reduced across ALL ranks (SUM wet/vol, MAX depth/speed, MIN
            # wet inradius; TASK-4316 adds the engine's volume, boundary-flux
            # and fractional-step integrals and the CFL-peak MAXLOC), so this
            # COLLECTIVE must run on every rank at
            # the yieldstep boundary. Calling it inside the myid==0 block
            # would deadlock rank 0's allreduce against the other ranks'
            # evolve-internal collectives. Serial runs skip MPI entirely
            # (launcher-env gate — zero mpi4py import cost).
            flow = collect_flow_scalars(domain)
            if anuga.myid == 0:
                stop = time.time()
                percentage_done = round(t * 100 / duration, 1)
                # W6 (TASK-1044) — numeric progress flows via on_progress;
                # on_status is reserved for state words ('error' below stays).
                # D7 (TASK-2672): the container computes NO ETA — the server
                # derives it from the progress history (the old elapsed-ratio
                # math lived here and is deliberately deleted, not moved).
                callback.on_progress(percentage_done)
                duration_seconds = round(stop - start)
                minutes, seconds = divmod(duration_seconds, 60)
                memory_percent = psutil.virtual_memory().percent
                memory_usage = psutil.virtual_memory().used
                memory_usage_logs.append(memory_usage)
                mem_mb = memory_usage / (1024 * 1024)
                # Per-yieldstep diagnostics. t is already simulation-relative here
                # (finaltime=duration, no set_starttime), so pass it straight through.
                # `flow` carries the globally-reduced scalars (TASK-2675).
                diag = monitor.record(t, wall_time_s=stop - start, mem_mb=mem_mb,
                                      flow=flow)
                logger.info(
                    f'{percentage_done}% | {minutes}m {seconds}s | '
                    f'mem: {memory_percent}% | disk: {psutil.disk_usage("/").percent}% | '
                    f'{model_datetime_iso(model_start, t)} | '
                    + monitor.format_log_suffix(diag)
                )
                start = time.time()
        # Evolve done — clear the phase so post-processing (sww_merge / result
        # publish) isn't attributed to 'evolve' (TASK-1910).
        phase_tracker.set_phase(None)
        # TASK-3775: rain mass check — expected (inputs) vs applied (rain
        # operators' cumulative influx). COLLECTIVE: every rank reduces.
        _rain = run_rain_check(
            domain, input_data,
            model_start=input_data['scenario_config'].get('model_start') or '1/1/1970',
            duration_s=duration, factor=defaults.RAINFALL_FACTOR,
            is_rank0=(anuga.myid == 0), log=logger,
        )
        if monitor is not None:
            monitor.set_rain_check(_rain)
        if culvert_coupler is not None:
            # TASK-3642: close SWMM, write the per-culvert series + D16 metrics into <output>/culverts/.
            from run_anuga.culverts.outputs import write_culvert_outputs
            write_culvert_outputs(input_data['output_directory'], culvert_results, culvert_coupler, log=logger)
        barrier()
        domain.sww_merge(verbose=True, delete_old=True)
        barrier()
        if anuga.myid == 0:
            # Write run_diagnostics_N.csv + run_summary_N.json (stability/outcome).
            # Guarded: telemetry failure must not abort the handoff (TASK-2033).
            finalize_monitor_safely(monitor)
            max_memory_usage = int(round(max(memory_usage_logs)))
            callback.on_metric('memory_used', max_memory_usage)
            logger.info("Processing results...")
            # TASK-1954: tag post_process_sww as the 'cog-export' phase so
            # observed.phase_durations_s captures the publish taxonomy
            # (build = mesh-gen + raster-read + distribute, solve = evolve,
            # publish = cog-export + archive).
            with phase_tracker.phase(phase_tracker.PHASE_COG_EXPORT):
                post_process_sww(package_dir, run_args=run_args, domain=domain)
    except Exception as exc:
        callback.on_status('error')
        logger.error(f"{traceback.format_exc()}")
        # TASK-3657 / TASK-3698: MPI Abort below kills this process before
        # run_and_report's own except can post the terminal error event, so EVERY
        # failure is reported HERE, first, once, on rank 0. A CulvertBuildError is
        # written in plain words for the user and is posted as is; any other
        # failure carries its traceback, in the shape run_and_report would post
        # (hydrata's Run.user_message never echoes raw exception text).
        if telemetry_client is not None and anuga.myid == 0:
            from run_anuga._handoff import _report_terminal_error_once
            message = str(exc) if isinstance(exc, CulvertBuildError) else f"{exc}\n{traceback.format_exc()}"
            _report_terminal_error_once(telemetry_client, exc, message)
        # Belt-and-braces in case a caller clobbered logger.handlers.
        print(traceback.format_exc(), file=sys.stderr)
        sys.stderr.flush()
        # Tear down COMM_WORLD so other ranks don't spin at the next barrier.
        try:
            from mpi4py import MPI
            MPI.COMM_WORLD.Abort(1)
        except Exception:
            logger.exception('MPI_Abort failed')
        raise
    finally:
        try:
            _finalize_with_timeout(finalize)
        finally:
            try:
                callback.close()
            except Exception:
                logger.exception('callback.close() raised; suppressed')
    logger.info(f"finished run: {input_data['run_label']}")


def main():
    """REFUSED entry point (TASK-2692, epic 2662 W5).

    ``python -m run_anuga.run`` was the pre-Batch, username/password dialect: it
    ran the sim directly and, on failure, POSTed
    ``/api/v2/anuga/runs/<id>/error/`` via ``_report_run_error``. That route is
    a 410 tombstone as of this task, and there is no honest way to keep this
    entry point:

    * CONVERTING it to the events protocol is impossible without inventing a
      channel. The protocol is keyed on a TaskMonitor Process uuid handed to
      the container by a dispatcher; nothing dispatches this entry point (the
      packaged console script is ``run-anuga = run_anuga.cli:main``, both
      dispatchers shell ``run_anuga.cli run-and-report``, and no caller of
      ``python -m run_anuga.run`` exists in the fleet). It also has NO result
      channel at all — it never reported a result even before W5 — so an
      events port would be an error-only half-dialect that can flip a Run to
      ERROR but never complete one. That is precisely the "half a channel"
      defect epic 2662 exists to kill.
    * SILENTLY DROPPING the reporter would leave a duplicate of
      ``run_anuga.cli run`` still wearing the legacy username/password
      signature — a live trap where a developer points it at a real
      ``control_server`` and the server learns NOTHING, not even the failure.

    So it refuses, loudly, and names the two supported entry points. Nothing is
    lost: ``run_anuga.cli run`` is the ad-hoc, deliberately-unreported runner
    (same ``run_sim`` call, same arguments), and ``run_anuga.cli
    run-and-report`` is the reported one.
    """
    print(
        "python -m run_anuga.run is no longer a supported entry point.\n"
        "\n"
        "It was the pre-Batch username/password dialect, and its only channel to\n"
        "the control server (POST /api/v2/anuga/runs/<id>/error/) was removed in\n"
        "epic 2662 W5 (TASK-2692) along with the rest of the legacy per-tool\n"
        "routes. It never had a result channel, so there is nothing to port.\n"
        "\n"
        "Use instead:\n"
        "  python -m run_anuga.cli run <package_dir>              "
        "# ad-hoc, reports nothing\n"
        "  python -m run_anuga.cli run-and-report <package_dir>   "
        "# reports via the events protocol\n"
        "                                                        "
        "# (needs HYDRATA_PROCESS_ID)\n",
        file=sys.stderr,
    )
    return 2


if __name__ == '__main__':
    sys.exit(main())
