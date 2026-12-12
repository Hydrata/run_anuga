import logging
import math

from run_anuga import defaults
from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter
from run_anuga.rain_check import tag_rain_operator
from run_anuga.run_utils.outline import (
    _extract_polygon_outer_ring,
    _flatten_line_coordinates,
    check_water_features_inside_outline,
)

logger = logging.getLogger(__name__)
install_mname_filter(logger)


def compute_yieldstep(duration):
    """Calculate yield step interval for the simulation evolve loop.

    Returns an integer number of seconds, clamped to
    [MIN_YIELDSTEP_S, MAX_YIELDSTEP_S]. Single source of truth for the
    yieldstep used by run.py (ported from run_anuga main; logically identical
    to the prior inline computation).
    """
    base_step = math.floor(duration / defaults.MAX_YIELDSTEPS)
    yieldstep = max(base_step, defaults.MIN_YIELDSTEP_S)
    return min(yieldstep, defaults.MAX_YIELDSTEP_S)


def make_frictions(input_data):
    # Raster precedence (TASK-830 / TASK-1259 / TASK-3928 / TASK-4827): a
    # friction raster sets the base Manning's value at full raster resolution.
    # Per-building Manning's-n patches (method='Mannings') and drawn friction
    # polygons are more specific, so they must STILL win over the raster.
    # ANUGA's composite_quantity_setting_function is FIRST-match ("the first
    # elements of the list are given priority"; later entries only set points
    # still unset), so the order is: building patches, drawn friction polygons,
    # then the raster Extent. Extent is legal last (only 'All' must be last) and
    # resolves to the raster's own footprint. No 'All' fallback with a raster.
    #
    # Without a raster: building + friction polys + 'All' fallback.
    # See docs/reports/2026-05-13-q-1-task-830-friction-raster-attachment.html.
    frictions = list()
    if input_data.get('building'):
        for building in input_data['building']['features']:
            if building.get('properties').get('method') == 'Mannings':
                building_polygon = _extract_polygon_outer_ring(building.get('geometry'))
                frictions.append((building_polygon, defaults.BUILDING_MANNINGS_N,))
    if input_data.get('friction'):
        for friction in input_data['friction']['features']:
            friction_polygon = _extract_polygon_outer_ring(friction.get('geometry'))
            friction_value = friction.get('properties').get('mannings')
            frictions.append((friction_polygon, friction_value,))
    if input_data.get('friction_raster_filename'):
        frictions.append(['Extent', input_data['friction_raster_filename']])
    else:
        frictions.append(['All', defaults.DEFAULT_MANNINGS_N])
    return frictions


def make_raised_elevation_pairs(input_data):
    """Build (polygon, raised_height) pairs for Raised-method buildings.

    TASK-1299: The Raised method applies a post-mesh elevation correction to
    building footprints. This replaces the old universal +5m DEM-burn: only
    buildings with method='Raised' get an elevation adjustment, and the height
    is per-building (defaulting to Scenario.default_raised_height via the
    scenario_config key 'default_raised_height').

    Returns a list of (polygon_coords, height_m) pairs, empty if no Raised
    buildings are present. Caller applies these via
    composite_quantity_setting_function AFTER the base DEM elevation is seated.
    """
    default_raised_height = float(
        input_data.get('scenario_config', {}).get('default_raised_height', defaults.BUILDING_BURN_HEIGHT_M)
    )
    pairs = []
    if not input_data.get('building'):
        return pairs
    for building in input_data['building']['features']:
        method = building.get('properties', {}).get('method')
        if method != 'Raised':
            continue
        height = building.get('properties', {}).get('raised_height')
        height = float(height) if height is not None else default_raised_height
        polygon = _extract_polygon_outer_ring(building.get('geometry'))
        pairs.append((polygon, height))
    return pairs


def apply_raised_elevation_correction(domain, raised_pairs):
    """Add per-building Raised heights to a built domain's centroid elevation.

    TASK-2149 (F1): the point-in-polygon test MUST use ABSOLUTE centroid coordinates
    — make_raised_elevation_pairs returns polygons in absolute UTM. Testing LOCAL
    centroids (get_centroid_coordinates(absolute=False)) silently returned zero hits
    whenever the mesh carried a nonzero geo_reference offset (every local-offset mesh,
    i.e. every prod sim before the mesh geo-ref fix), so Raised heights were never
    applied. Using absolute=True makes the correction offset-independent — it works on
    both the absolute-UTM no-hole mesh and the local-offset hole mesh.

    Returns the number of Raised buildings that matched at least one centroid.
    """
    from anuga.geometry.polygon import inside_polygon
    centroids = domain.get_centroid_coordinates(absolute=True)
    elev = domain.get_quantity('elevation').get_values(location='centroids')
    applied = 0
    for poly_coords, height_m in raised_pairs:
        if not poly_coords:
            continue
        inside_idx = inside_polygon(centroids, poly_coords)
        if len(inside_idx) > 0:
            elev[inside_idx] += height_m
            applied += 1
    domain.set_quantity('elevation', elev, location='centroids')
    return applied


def apply_negative_depth_protection(domain):
    """Run ANUGA's own negative-depth protection on ``domain`` iff any centroid
    is dry-above-stage (stage < elevation). Returns True if protection ran.

    TASK-2226 — defense-in-depth for run 1283's negative-inlet-volume assert.
    ANUGA's serial evolve calls protect_against_infinitesimal_and_negative_
    heights() before any operator's first ``__call__``, so a serial
    Inlet_operator never sees a negative inlet volume even when a Raised
    building (or any bed cell above stage=0.0) leaves the inlet region
    dry-above-stage. The PARALLEL path's Parallel_Inlet_operator asserts on that
    negative volume at the FIRST evolve step — BEFORE the scattered sub-domains
    ever reach protect (run 1283: MPI_ABORT rank 10,
    anuga/parallel/parallel_inlet_operator.py:121). Calling this on the whole
    rank-0 domain, pre-distribute(), makes the serial and parallel paths clip
    identically.

    It is idempotent with evolve's own protect — a successful run is unchanged;
    the only observable effect is preventing that first-step assert. The
    gn_anuga build-time guard (assert_inflow_does_not_overlap_raised_building,
    epic 2204 W4) blocks the KNOWN geometry conflict at build time; this closes
    the residual class the guard cannot see — any mechanism that leaves an inlet
    region dry-above-stage.
    """
    stage_centroids = domain.quantities['stage'].centroid_values
    elevation_centroids = domain.quantities['elevation'].centroid_values
    # centroid_values are numpy arrays; use the array's own .any() so run_utils
    # needs no module-level numpy import.
    if (stage_centroids < elevation_centroids).any():
        domain.protect_against_infinitesimal_and_negative_heights()
        return True
    return False


def build_time_boundary_function(time_boundary_features, defaults=None):
    """Build the function passed to ``anuga.Time_boundary(domain, function=...)``.

    The Anuga Time boundary expects a callable ``f(t_seconds) -> [stage,
    xmom, ymom]`` returning conserved-quantity values for the model time t.

    Inputs:
        time_boundary_features: a list of GeoJSON Feature dicts with
            ``properties.boundary == 'Time'`` and a ``properties.data``
            value that has already been resolved server-side to either:
              * a numeric stage value (constant case), or
              * a list of ``{timestamp: ISO8601, value: number}`` dicts
                (timeseries case).

        defaults: the run_anuga.defaults module (or any object exposing
            float-coercible attributes). Currently unused but accepted for
            forward-compat — leaves room for momentum or factor defaults.

    Anuga's tag system collapses multiple Time-boundary features under a
    single 'Time' tag. We use the first feature's data and log a warning
    if there are multiple distinct Time boundaries — this is an authoring
    issue rather than a code limitation, and it surfaces clearly in logs.
    """
    if not time_boundary_features:
        raise ValueError(
            'build_time_boundary_function() called with no features'
        )
    if len(time_boundary_features) > 1:
        logger.warning(
            'Multiple Time boundary features supplied (%d); only the first '
            "will be applied (Anuga collapses them all under one 'Time' tag)",
            len(time_boundary_features),
        )

    first = time_boundary_features[0]
    data = (first.get('properties') or {}).get('data')

    # Constant case: a single numeric stage value applied for all t.
    if data is None:
        # Don't blow up at parse time — let Anuga surface the failure when
        # it tries to evaluate the function. Constant 0 is the safest default.
        logger.error(
            "Time boundary feature %s has no resolved data; defaulting to 0.0",
            first.get('id'),
        )
        return lambda t: [0.0, 0.0, 0.0]
    if isinstance(data, (int, float)):
        constant = float(data)
        return lambda t: [constant, 0.0, 0.0]
    if isinstance(data, str):
        # Shouldn't happen if Boundary.make_file did its job, but tolerate
        # a numeric string just in case.
        try:
            constant = float(data)
            return lambda t: [constant, 0.0, 0.0]
        except (TypeError, ValueError):
            raise ValueError(
                f'Time boundary data must be numeric or a list of '
                f'{{timestamp, value}} dicts, got string {data!r} that '
                f'could not be float-coerced'
            )

    # TimeSeries case: a list of {timestamp, value} dicts.
    if not isinstance(data, list) or not data:
        raise ValueError(
            f'Time boundary data must be numeric or a non-empty list of '
            f'{{timestamp, value}} dicts, got: {type(data).__name__}'
        )

    numpy = import_optional("numpy")
    pd = import_optional("pandas")

    timestamps = []
    values = []
    for row in data:
        ts = row.get('timestamp') if isinstance(row, dict) else None
        val = row.get('value') if isinstance(row, dict) else None
        if ts is None or val is None:
            raise ValueError(
                f'Time boundary data row missing timestamp or value: {row!r}'
            )
        timestamps.append(pd.to_datetime(ts, utc=True))
        values.append(float(val))

    # Convert timestamps → seconds since the first sample. The Anuga function
    # is called with model-time-in-seconds (starting at 0).
    timestamps_sec = numpy.array(
        [(t - timestamps[0]).total_seconds() for t in timestamps],
        dtype=float,
    )
    values_arr = numpy.array(values, dtype=float)

    def _time_function(t):
        # numpy.interp clamps below[0]→values[0] and above[-1]→values[-1],
        # which matches the Inflow timeseries semantics (forward-fill at edges).
        stage = float(numpy.interp(float(t), timestamps_sec, values_arr))
        return [stage, 0.0, 0.0]

    return _time_function


def describe_empty_merge(name, stamps, values, window_start, window_end):
    """The TASK-2155 guard's message for a series that merged to all-NaN,
    naming the REAL cause (TASK-2947 (c)): the series has no values, its
    stamps carry fractional seconds that land on no whole-second row of the
    model's per-second index, or it has no overlap with the model window.

    ``stamps`` are the parsed (UTC) series timestamps and ``values`` the
    numeric values (None already coerced to NaN); both pandas Series.
    """
    series_start, series_end = stamps.min(), stamps.max()
    spans = (
        f"series spans [{series_start}, {series_end}] and the model window "
        f"is [{window_start}, {window_end}]"
    )
    in_window = (stamps >= window_start) & (stamps <= window_end)
    if values.isna().all() or (in_window.any() and values[in_window].isna().all()):
        cause = "has no values inside the model window (every value is empty)"
    elif in_window.any() and (stamps[in_window] != stamps[in_window].dt.floor('s')).all():
        cause = (
            "has fractional-second timestamps that land on no whole-second "
            "step of the model"
        )
    else:
        cause = "has no overlap with the model window"
    return (
        f"Series '{name}' {cause}: {spans}. Applying this series would "
        f"silently yield zero rain/inflow for the entire simulation — "
        f"aborting instead."
    )


def apply_inflows_to_domain(
    input_data,
    domain,
    start,
    duration,
    Polygonal_rate_operator,
    Inlet_operator,
    defaults_module=None,
):
    """Apply Rainfall, Surface and Catchment inflows to an Anuga ``domain``.

    Inflow.make_file() server-side resolves each feature's ``properties.data``
    via FeatureDataMixin (TASK-820) to one of:

      * a list of ``{timestamp: ISO8601, value: number}`` dicts (timeseries case),
      * a float (constant case, from ``data_constant`` or numeric legacy value),
      * ``None`` (no resolved value, e.g. a legacy free-text row with neither
        ``data_constant`` nor ``data_timeseries_id`` set).

    This function guards at the consumption boundary, mirroring the contract
    enforced by ``build_time_boundary_function``. Side effects:

      * For each Rainfall inflow, register a ``Polygonal_rate_operator`` on
        ``domain`` with a positive ``RAINFALL_FACTOR``.
      * For each Catchment polygon, register a ``Polygonal_rate_operator``
        with a *negative* ``RAINFALL_FACTOR`` (the catchment absorbs the rain
        falling on it and re-introduces it as a Surface inflow elsewhere).
      * For each Surface inflow line, register an ``Inlet_operator``.

    TASK-3457 (D4): before ANY operator is registered, a surface inflow or
    catchment with NO part inside the outline blocks the run
    (``check_water_features_inside_outline``). Anything that reaches inside is
    passed to ANUGA unchanged; ANUGA uses only the in-domain triangles.

    Raises:
        ValueError: FEATURE_OUTSIDE_ERROR — a water feature wholly outside.
        NotImplementedError: if a catchment is paired with a timeseries
            rainfall (catchments need a single uniform rate), or if more than
            one rainfall polygon is paired with a catchment.

    Returns a dict ``{feature_id: callable}`` of the inflow callables created,
    primarily for test introspection.
    """
    pd = import_optional("pandas")
    if defaults_module is None:
        defaults_module = defaults

    rainfall_inflow_polygons = (input_data.get('rainfall') or {}).get('features', []) or []
    surface_inflow_lines = (input_data.get('inflow') or {}).get('features', []) or []
    catchment_polygons = (
        [feature for feature in input_data.get('catchment').get('features')]
        if input_data.get('catchment') else []
    )
    # Once, BEFORE any operator is registered, so nothing is half-applied.
    check_water_features_inside_outline(
        input_data.get('boundary_polygon'),
        inflow_geojson={'features': surface_inflow_lines},
        catchment_geojson={'features': catchment_polygons},
        rainfall_geojson={'features': rainfall_inflow_polygons},
    )

    datetime_range = pd.date_range(start=start, periods=duration + 1, freq='s')
    inflow_dataframe = pd.DataFrame(datetime_range, columns=['timestamp'])
    inflow_functions = dict()

    def create_inflow_function(dataframe, name):
        def rain(time_in_seconds):
            t_sec = int(math.floor(time_in_seconds))
            return dataframe[name][t_sec]
        rain.__name__ = name
        return rain

    def _merge_timeseries(name, rows, zero_after_last_block=False):
        """Merge a timeseries list of ``{timestamp, value}`` dicts into
        ``inflow_dataframe`` under column ``name``, ffill-aligned to the
        model's per-second timestamp index.

        ``zero_after_last_block`` (TASK-3547, rainfall hyetographs): each row
        is a block lasting until the next row, and the LAST block lasts the
        series' own final interval (last_t - previous_t); after it ends the
        rate is 0 instead of the last value held to the end of the run. A
        one-row series has no interval to end on and stays a held rate.

        Timezone contract (TASK-3802, epic 3801 D4; documented by TASK-2947):
        naive stamps are UTC. Hydrata converts each series from its
        TimeSeries.timezone to UTC before packaging and emits NAIVE UTC
        stamps, and this function reads a naive stamp as UTC
        (``tz_localize('UTC')``); 'Z' and '+00:00' stamps (TASK-4295) are
        already UTC and merge identically.

        Stamps are whole seconds on the model's index: fractional seconds are
        rounded to the nearest second and a repeated stamp keeps its last
        value, each with a warning naming the series (TASK-2947).
        """
        nonlocal inflow_dataframe
        new_dataframe = pd.DataFrame(rows)
        # TASK-2947 (b2): format='ISO8601' parses each stamp on its own, so a
        # list mixing 'T00:00:00' and 'T00:05:00.5' no longer raises
        # "unconverted data remains" (pandas infers one format from row 1).
        # TASK-4831 (epic 4814 W1.3): utc=True converts every stamp to its UTC instant, so a column holding +11:00 and +10:00
        # rows (a series across a daylight-saving change) keeps every instant instead of raising "Mixed timezones" or being
        # read as object dtype; a naive stamp is read as UTC, as before.
        new_dataframe['timestamp'] = pd.to_datetime(new_dataframe['timestamp'], format='ISO8601', utc=True)
        new_dataframe[name] = pd.to_numeric(new_dataframe['value'])
        # Naive stamps are UTC (TASK-3802; see the docstring). Pinned by
        # test_naive_z_and_utc_offset_stamps_are_utc.
        if inflow_dataframe['timestamp'].dt.tz is None:
            inflow_dataframe['timestamp'] = inflow_dataframe['timestamp'].dt.tz_localize('UTC')
        if new_dataframe['timestamp'].dt.tz is None:
            new_dataframe['timestamp'] = new_dataframe['timestamp'].dt.tz_localize('UTC')
        parsed_stamps, parsed_values = new_dataframe['timestamp'], new_dataframe[name]
        # TASK-2947 (b): the merge below is an exact-equality join on a
        # whole-second index, so a fractional-second stamp would match no
        # row and its sample would be silently DROPPED. Round explicitly to
        # the nearest whole second (pandas rounds a .5 tie to even) and say so.
        fractional = new_dataframe['timestamp'] != new_dataframe['timestamp'].dt.floor('s')
        if fractional.any():
            logger.warning(
                "Series '%s': %d of %d timestamps have fractional seconds; "
                "rounded to the nearest whole second (the model steps on "
                "whole seconds)", name, int(fractional.sum()), len(new_dataframe),
            )
            new_dataframe['timestamp'] = new_dataframe['timestamp'].dt.round('s')
        # TASK-2947 (a): a DUPLICATE stamp would add a row to the per-second
        # frame and shift every later positional lookup by one second. Keep
        # the LAST value for a repeated stamp (also catches two stamps that
        # rounding made equal).
        duplicated = new_dataframe['timestamp'].duplicated(keep='last')
        if duplicated.any():
            logger.warning(
                "Series '%s': %d duplicate timestamps; kept the last value "
                "for each", name, int(duplicated.sum()),
            )
            new_dataframe = new_dataframe[~duplicated]
        # TASK-2816 — narrow to the merge keys before merging. The raw
        # 'value' column otherwise leaks into inflow_dataframe on every
        # merge and collides across series: merge 2 suffixes it to
        # value_x/value_y, merge 3 re-adds a bare 'value', and merge 4
        # raises pandas.errors.MergeError — killing every 4+-timeseries
        # model (3 inflows + 1 rainfall is the canonical shape).
        new_dataframe = new_dataframe[['timestamp', name]]
        inflow_dataframe = pd.merge(inflow_dataframe, new_dataframe, how='left', on='timestamp')
        inflow_dataframe.ffill(inplace=True)

        # TASK-2155 (epic 2147 W2) — a series whose timestamps don't overlap
        # the model window AT ALL (e.g. a decades-old model_start mismatch)
        # left-merges to every row NaN; ffill can't invent values before the
        # first real sample, so the column stays entirely NaN. That silently
        # applies ZERO rain/inflow for the whole run with no error or log.
        # Operator decision: ERROR the run, NEVER warn-and-continue. A
        # PARTIAL lead-in gap (series starts partway through the window) is
        # NOT this failure mode and must not raise — only ALL-NaN does.
        # TASK-2947 (c): the message names the real cause (no values,
        # fractional stamps, or no overlap), not always "ZERO overlap".
        if inflow_dataframe[name].isna().all():
            raise ValueError(describe_empty_merge(
                name, parsed_stamps, parsed_values,
                inflow_dataframe['timestamp'].min(), inflow_dataframe['timestamp'].max(),
            ))

        # TASK-2825 (epic 2815 W1.6) — a PARTIAL lead-in gap (series starts
        # partway through the window) passes the guard above with its lead-in
        # seconds still NaN: ffill has nothing to fill from before the first
        # sample, and create_inflow_function would hand that NaN straight to
        # ANUGA. PROVEN on a real domain: a NaN rate writes NaN into stage on
        # the operator's triangles at the first step and never recovers
        # (`rate >= 0.0` is False for NaN, so the negative-rate branch runs
        # num.maximum(NaN, -heights) -> NaN). Before a series' first sample
        # the model gets ZERO — the same "nothing yet" that default_rate=0.00
        # already expresses for out-of-range times. Done HERE, per merge,
        # because each closure keeps the frame object as bound at its
        # creation (see create_inflow_function): a single fill on the final
        # frame would only ever reach the last-merged series. Must stay
        # AFTER the all-NaN guard, which it would otherwise mask.
        inflow_dataframe[name] = inflow_dataframe[name].fillna(0.0)

        # TASK-3547 (operator decision 08-10-26, option B) — a hyetograph's
        # last block ends; it does not keep raining until the run ends.
        if zero_after_last_block:
            stamps = new_dataframe['timestamp'].drop_duplicates().sort_values()
            if len(stamps) >= 2:
                block_end = stamps.iloc[-1] + (stamps.iloc[-1] - stamps.iloc[-2])
                inflow_dataframe.loc[inflow_dataframe['timestamp'] >= block_end, name] = 0.0

    for inflow_polygon in rainfall_inflow_polygons:
        polygon_name = inflow_polygon.get('id')
        data = inflow_polygon.get('properties').get('data')
        if data is None:
            logger.warning(
                "Rainfall inflow %s has no resolved data (data_constant "
                "and data_timeseries_id both unset); skipping",
                polygon_name,
            )
            continue
        if isinstance(data, list):
            _merge_timeseries(polygon_name, data, zero_after_last_block=True)
        else:
            inflow_dataframe[polygon_name] = float(data)
        inflow_function = create_inflow_function(inflow_dataframe, polygon_name)
        inflow_functions[polygon_name] = inflow_function
        geometry = _extract_polygon_outer_ring(inflow_polygon.get('geometry'))
        # TASK-3775: tagged so the run summary's rain check can sum what the
        # rain operators applied (catchment operators below stay untagged).
        tag_rain_operator(Polygonal_rate_operator(
            domain,
            rate=inflow_function,
            factor=defaults_module.RAINFALL_FACTOR,
            polygon=geometry,
            default_rate=0.00,
        ))

    if len(rainfall_inflow_polygons) > 1 and len(catchment_polygons) > 0:
        # Fail-fast BEFORE the catchment loop so no Polygonal_rate_operator
        # side effects are registered on a configuration we cannot honour.
        raise NotImplementedError(
            'Cannot handle multiple rainfall polygons together with catchment '
            'hydrology.'
        )

    if len(rainfall_inflow_polygons) >= 1 and len(catchment_polygons) > 0:
        first_rainfall_data = rainfall_inflow_polygons[0].get('properties').get('data')
        if first_rainfall_data is None:
            raise NotImplementedError(
                'Catchment hydrology requires the first rainfall inflow to '
                'have a resolved data value, got None. Set a data_constant '
                'or data_timeseries_id on the first rainfall, or remove the '
                'catchment.'
            )
        if isinstance(first_rainfall_data, list):
            # Catchments use a SINGLE uniform rate, which is undefined for a
            # time-varying input. Surface the limitation clearly.
            raise NotImplementedError(
                'Catchment hydrology with a timeseries rainfall inflow is '
                'not supported. Use a constant rainfall value or remove the '
                'catchment.'
            )
        for catchment_polygon in catchment_polygons:
            uniform_rainfall_rate = float(first_rainfall_data)
            polygon_name = catchment_polygon.get('id')
            inflow_dataframe[polygon_name] = uniform_rainfall_rate
            inflow_function = create_inflow_function(inflow_dataframe, polygon_name)
            geometry = _extract_polygon_outer_ring(catchment_polygon.get('geometry'))
            Polygonal_rate_operator(
                domain,
                rate=inflow_function,
                factor=-defaults_module.RAINFALL_FACTOR,
                polygon=geometry,
                default_rate=0.00,
            )

    for inflow_line in surface_inflow_lines:
        polyline_name = inflow_line.get('id')
        data = inflow_line.get('properties').get('data')
        if data is None:
            logger.warning(
                "Surface inflow %s has no resolved data (data_constant "
                "and data_timeseries_id both unset); skipping",
                polyline_name,
            )
            continue
        if isinstance(data, list):
            _merge_timeseries(polyline_name, data)
        else:
            inflow_dataframe[polyline_name] = float(data)
        inflow_function = create_inflow_function(inflow_dataframe, polyline_name)
        inflow_functions[polyline_name] = inflow_function
        geometry = _flatten_line_coordinates(inflow_line.get('geometry'))
        Inlet_operator(domain, geometry, Q=inflow_function)

    return inflow_functions
