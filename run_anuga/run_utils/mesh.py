import logging
import re

from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter
from run_anuga.breakline_conditioner import condition_breaklines
from run_anuga.run_utils.outline import _extract_polygon_outer_ring

logger = logging.getLogger(__name__)
install_mname_filter(logger)


def get_utm_geo_reference(epsg_str):
    """
    TASK-1260: Derive an anuga.Geo_reference from an EPSG string using pyproj.

    Replaces the fragile ``int(epsg[-2:])`` slice (e.g. "EPSG:32601"[-2:] →
    "01" → zone=1 works, but edge cases like 3-digit zones could fail).
    pyproj reliably extracts the UTM zone number for both pure-UTM (32655/32755)
    and projected CRS whose name includes 'zone NN' (28355 / MGA).

    Parameters
    ----------
    epsg_str : str
        EPSG code, either "EPSG:32755" or bare "32755".

    Returns
    -------
    anuga.Geo_reference
        With ``zone`` set to the correct UTM zone integer.
    """
    anuga = import_optional("anuga")
    pyproj = import_optional("pyproj")
    CRS = pyproj.CRS

    # Normalise to integer EPSG code
    epsg_clean = epsg_str.strip()
    if ':' in epsg_clean:
        epsg_int = int(epsg_clean.split(':')[-1])
    else:
        epsg_int = int(epsg_clean)

    crs = CRS.from_epsg(epsg_int)

    # pyproj.CRS.utm_zone returns e.g. "55N", "55S", "1N", or None for
    # projected CRS that are not pure UTM (e.g. GDA94/MGA).
    utm_zone_str = crs.utm_zone
    if utm_zone_str:
        zone = int(re.search(r'\d+', utm_zone_str).group())
        # TASK-2634: the hemisphere letter is right there in utm_zone_str —
        # derive it directly instead of relying on anuga.Geo_reference's
        # epsg-numeric-range auto-inference (which only covers WGS84 UTM
        # codes 32601-32660/32701-32760).
        hemisphere = 'northern' if utm_zone_str.upper().endswith('N') else 'southern'
    else:
        # Fall back to parsing the CRS name (e.g. "GDA94 / MGA zone 55").
        # National-grid CRSs like GDA94/GDA2020 MGA have no utm_zone
        # hemisphere letter from pyproj, so derive hemisphere from the CRS's
        # area-of-use latitude bounds instead (negative = southern).
        m = re.search(r'zone\s+(\d+)', crs.name, re.IGNORECASE)
        if not m:
            raise ValueError(
                f"Cannot determine UTM zone from EPSG:{epsg_int} "
                f"(name={crs.name!r}, utm_zone={utm_zone_str!r}). "
                "Provide a UTM or MGA projected CRS."
            )
        zone = int(m.group(1))
        area = crs.area_of_use
        if area is not None and area.south is not None and area.north is not None:
            hemisphere = 'southern' if (area.south + area.north) < 0 else 'northern'
        else:
            hemisphere = 'undefined'

    # TASK-2634: pass hemisphere= and epsg= through so the constructed
    # Geo_reference carries correct false_easting/false_northing/epsg for
    # the given EPSG (anuga_core fork commit 7565d91f) — previously only
    # zone= was passed, leaving hemisphere='undefined',
    # false_easting=false_northing=0, epsg=None on every new SWW.
    return anuga.Geo_reference(zone=zone, hemisphere=hemisphere, epsg=epsg_int)


def create_anuga_mesh(input_data):
    """Create the ANUGA mesh from boundary, regions, buildings and breaklines.

    Building method routing (ADR-4, TASK-1269/1270):
      Reflective → interior_hole with reflective wall tags (the mesh void path).
                   Sliver-merge applied before passing to Triangle (TASK-1270,
                   ported from run_anuga 5604fc1). NO DEM burn for Reflective.
      Mannings   → friction zone only; not a mesh hole; handled in make_frictions.
      Raised     → post-mesh elevation correction (handled in run.py after meshing).

    The universal gdal_rasterize burn that previously hit EVERY building is
    REMOVED here. Only the Raised method applies an elevation change, and that
    happens post-mesh as a Domain quantity correction (TASK-1299).

    Mesh geo-reference (TASK-2149): for the NO-HOLE path we pass an absolute-UTM
    mesh_geo_reference (via get_utm_geo_reference); for the WITH-HOLE path we pass
    None and let ANUGA compute a local lower-left offset. Triangle's triangulation
    is float-rounding-sensitive to the coordinate ORIGIN, so the two choices yield
    slightly different tilings. Absolute-UTM is field-validated against the Merewether
    ARR benchmark (local offset mis-placed nodes onto knife-edge DEM walls → failed
    ARR + stability). The local offset is retained for hole-bearing meshes only,
    because absolute coordinates near Reflective hole boundaries produced degenerate
    near-zero-area triangles in the 5604fc1 investigation. (That was NOT a float32
    problem — ANUGA/Triangle coordinates are float64 — the hole-sliver mitigation is
    the unary_union sliver-merge in make_interior_holes_and_tags.)
    """
    anuga = import_optional("anuga")
    mesh_filepath = input_data['mesh_filepath']
    triangle_resolution = (input_data['scenario_config'].get('resolution') ** 2) / 2
    interior_regions = make_interior_regions(input_data)
    # TASK-1271: append breakline grading regions to the interior_regions list.
    breakline_regions = make_breaklines(input_data)
    if breakline_regions:
        logger.critical(f"make_breaklines: {len(breakline_regions)} buffer-ring regions added")
        interior_regions = interior_regions + breakline_regions
    interior_holes, hole_tags = make_interior_holes_and_tags(input_data)
    bounding_polygon = input_data['boundary_polygon']
    boundary_tags = input_data['boundary_tags']
    # TASK-1715: conform mesh edges ALONG each breakline (a Shewchuk Triangle PSLG
    # constraint), not merely grade density near it (the buffer rings above). The
    # build-time conditioner clips to the boundary, nodes crossings, dedupes and
    # drops sub-CFL segments so Triangle always gets a valid PSLG. Coords are
    # absolute (ANUGA offsets them by the boundary lower-left internally, the same
    # transform applied to boundary_polygon/interior_regions). Conform + grade
    # COMPOSE — the grading regions above are kept.
    breaklines = condition_breaklines(
        input_data.get('breakline'),
        bounding_polygon,
        default_near_spacing=input_data.get('scenario_config', {}).get(
            'default_near_spacing', 2.0),
    )
    if breaklines:
        logger.critical(f"condition_breaklines: {len(breaklines)} conforming breaklines passed to Triangle")
    # TASK-2149 — mesh geo-reference, field-validated against the Merewether ARR
    # urban-flood benchmark. Triangle's triangulation is float-rounding-sensitive
    # to the coordinate ORIGIN: the local lower-left offset that ANUGA applies when
    # mesh_geo_reference is None places mesh nodes slightly differently than
    # absolute-UTM coordinates do. On a knife-edge urban DEM (sharp ~3 m building
    # walls beside street-level gauges) that node shift lands nodes on the WALL
    # instead of the STREET, inflating peak stage at the gauges (Merewether ID0
    # +0.37 m, ID3 +0.55 m) — failing ARR validation AND tripping the CFL/implied-
    # speed stability heuristic. Feeding Triangle ABSOLUTE-UTM coordinates (no local
    # offset) reproduces the field-validated result exactly (ARR 5/5, stable).
    #
    # EXCEPTION: when interior holes are present (Reflective buildings), KEEP the
    # local offset — absolute coordinates near the hole boundaries produced degenerate
    # near-zero-area triangles in the 5604fc1 investigation. Holes are rare in
    # rain-on-grid; the common no-hole path is what the benchmark validates.
    mesh_geo_reference = None
    if not interior_holes:
        epsg = input_data['scenario_config'].get('epsg')
        if epsg:
            # Robust EPSG -> UTM-zone via pyproj (handles bare/prefixed/MGA codes and
            # raises a CLEAR error on a non-UTM CRS) — NOT the fragile int(epsg[-2:])
            # slice that TASK-1260 already retired.
            mesh_geo_reference = get_utm_geo_reference(epsg)
        else:
            # No epsg -> keep the local offset (pre-fix behaviour). Don't crash a
            # hole-free run that otherwise georeferences fine from the boundary CRS;
            # the absolute-UTM path simply needs a UTM/MGA epsg to engage.
            logger.warning("create_anuga_mesh: no epsg in scenario_config — mesh uses local offset")
    logger.critical(
        f"creating anuga_mesh (mesh_geo_reference="
        f"{'absolute-UTM' if mesh_geo_reference is not None else 'local-offset'})"
    )
    # TASK-1270: universal burn removed. Only Raised buildings apply a height
    # change (post-mesh, in run.py). Reflective is a mesh void; Mannings is friction-only.
    def _build_mesh(bl):
        return anuga.pmesh.mesh_interface.create_mesh_from_regions(
            bounding_polygon=bounding_polygon,
            boundary_tags=boundary_tags,
            maximum_triangle_area=triangle_resolution,
            interior_regions=interior_regions,
            interior_holes=interior_holes,
            hole_tags=hole_tags,
            mesh_geo_reference=mesh_geo_reference,
            filename=mesh_filepath,
            breaklines=bl,
            use_cache=False,
            verbose=False,
            fail_if_polygons_outside=False
        )

    # TASK-1715: a conditioned breakline is normally a valid Triangle PSLG, but the
    # conditioner cannot GUARANTEE every hand-drawn line yields a Triangle-acceptable
    # constraint (e.g. a line coincident with a boundary edge, or a crossing the noder
    # could not fully resolve). If Triangle rejects the conformed build, DEGRADE to
    # grading-only (breaklines=None — the pre-1715 behaviour; density is still graded
    # by the make_breaklines buffer rings above) rather than aborting the whole run at
    # mesh-gen. Only the with-breaklines attempt is guarded; a failure of the plain
    # build (OOM, bad boundary, …) still propagates.
    try:
        anuga_mesh = _build_mesh(breaklines if breaklines else None)
    except Exception as exc:
        if not breaklines:
            raise
        logger.critical(
            f"create_anuga_mesh: Triangle rejected the conformed breaklines "
            f"({exc!r}); retrying grading-only (breaklines=None) so the run proceeds "
            f"without edge conformance."
        )
        anuga_mesh = _build_mesh(None)
    logger.critical(f"mesh_triangle_count={len(anuga_mesh.tri_mesh.triangles)}")
    return mesh_filepath, anuga_mesh


def get_sql_triangles_from_anuga_mesh(anuga_mesh):
    vertices = anuga_mesh.tri_mesh.vertices
    triangles = anuga_mesh.tri_mesh.triangles
    output = "MULTIPOLYGON ("
    for triangle in triangles:
        # get coordinates:
        one = str(vertices[triangle[0]])[2:-1]
        two = str(vertices[triangle[1]])[2:-1]
        three = str(vertices[triangle[2]])[2:-1]
        four = str(vertices[triangle[0]])[2:-1]
        triangle_string = f"(({one},{two},{three},{four})),"
        output += str(triangle_string)
    output = output[:-1] + ")"
    return output


#: TASK-3186 (epic 3200, Option A) — the units marker a MeshRegion feature must
#: carry before its ``resolution`` is meshed. ``resolution`` is a target edge
#: LENGTH in metres (the scenario.resolution convention, promised by the UI
#: since gmc b9892e052); older import-authored layers stored ANUGA AREAS in the
#: same column, and nothing in a bare number says which. hydrata's
#: ``convert_mesh_region_units`` command stamps ``resolution_units = 'm'`` per
#: feature (converting √(2A) where the stored value was an area); layers created
#: after the fix get it as the column default. The marker travels INSIDE the
#: package's mesh_region GeoJSON, so a Batch-baked mesher sees it too.
MESH_REGION_UNITS_KEY = 'resolution_units'


MESH_REGION_UNITS_LENGTH_M = 'm'


class MeshRegionUnitsUnmarked(ValueError):
    """A mesh region with a ``resolution`` but no ``resolution_units == 'm'`` marker."""


def _mesh_region_units(properties):
    """The feature's units marker, matched case-insensitively on key and value."""
    for key, value in (properties or {}).items():
        if str(key).lower() == MESH_REGION_UNITS_KEY:
            return str(value).strip().lower() if value is not None else None
    return None


def make_interior_regions(input_data):
    """(polygon, maximum_triangle_area) per mesh-region feature.

    The stored ``resolution`` is an edge LENGTH; ANUGA wants an AREA, so the
    conversion ``res**2 / 2`` (the same as scenario.resolution in
    create_anuga_mesh, and as hydrata's estimator prices a region) happens HERE
    and nowhere else — make_breaklines already appends AREAS to the same
    interior_regions list, so converting at the consumer would square them.

    A feature with a resolution but without the length marker is REFUSED
    (MeshRegionUnitsUnmarked) rather than meshed: an unconverted stored area A
    would otherwise mesh at A²/2 — silently 4-50x coarser — while the estimate
    and every gate read healthy. A null resolution passes through unchanged.
    """
    interior_regions = list()
    unmarked = []
    if input_data.get('mesh_region'):
        outline = input_data.get('boundary_polygon')
        for index, mesh_region in enumerate(input_data['mesh_region']['features']):
            mesh_polygon = _extract_polygon_outer_ring(mesh_region.get('geometry'))
            properties = mesh_region.get('properties') or {}
            _warn_if_mesh_region_outside_outline(mesh_region.get('id'), mesh_polygon, outline)
            mesh_resolution = properties.get('resolution')
            if mesh_resolution is None:
                interior_regions.append((mesh_polygon, None,))
                continue
            if _mesh_region_units(properties) != MESH_REGION_UNITS_LENGTH_M:
                unmarked.append(str(mesh_region.get('id', f'#{index}')))
                continue
            interior_regions.append((mesh_polygon, (float(mesh_resolution) ** 2) / 2,))
    if unmarked:
        project = (input_data.get('scenario_config') or {}).get('project', '<project id>')
        raise MeshRegionUnitsUnmarked(
            f"Refusing to mesh project {project}: mesh region feature(s) {', '.join(unmarked)} "
            f"carry a resolution but no '{MESH_REGION_UNITS_KEY} = {MESH_REGION_UNITS_LENGTH_M}' "
            "marker, so it is unknown whether the stored value is an edge length (m) or a legacy "
            "ANUGA triangle area (m²). An operator must run: python manage.py "
            f"convert_mesh_region_units --project {project} --stored-as area|length --apply "
            "(area converts each value to sqrt(2*A); length only stamps the marker)."
        )
    return interior_regions


def _warn_if_mesh_region_outside_outline(region_id, mesh_polygon, outline):
    """TASK-3457 (A5): ANUGA (fail_if_polygons_outside=False) drops a region
    with any vertex outside the bounding polygon at log.info only. Say so."""
    if not outline or len(outline) < 3 or not mesh_polygon:
        return
    shapely_geometry = import_optional("shapely.geometry")
    domain = shapely_geometry.Polygon(outline)
    if not all(domain.covers(shapely_geometry.Point(p[0], p[1])) for p in mesh_polygon):
        logger.warning(
            "Mesh region %s is not wholly inside the model outline: ANUGA ignores it, "
            "so its resolution will not be applied.",
            region_id,
        )


def make_breaklines(input_data):
    """Build interior_regions from breaklines for distance-graded mesh sizing.

    TASK-1271 (W4.3): Breaklines force Triangle to align edges along linear
    features (walls, roads, levees). This function synthesises distance-graded
    mesh refinement around each breakline by emitting buffer rings at
    h_near, 2*h_near, 4*h_near … up to the scenario default spacing.

    Each ring is registered as an interior_region with max_area ≈ h²·√3/4
    (the equilateral triangle area for a side length of h). The rings are
    added to the existing interior_regions list so MeshRegion and breakline
    refinement compose cleanly.

    Shewchuk Triangle has no built-in grading — the buffer-ring approach
    synthesises it deterministically with canonical input ordering.

    SCOPE GUARDRAIL (operator 2026-05-29): grading quality is INFORMATIONAL
    only. If Triangle's output is coarser than ideal ("crappy but coarse" is
    fine). The ONE HARD FLOOR is no sub-CFL-area slivers from buffer seams.

    Parameters
    ----------
    input_data : dict
        Must contain 'breakline' (GeoJSON FeatureCollection) and optionally
        'scenario_config' with 'resolution' and 'default_near_spacing'.

    Returns
    -------
    list of (polygon, max_area) tuples — extend existing interior_regions with these.
    """
    if not input_data.get('breakline'):
        return []

    try:
        from shapely.geometry import shape as _shape
    except ImportError:
        logger.warning("shapely not available — breakline grading skipped")
        return []

    import math as _math

    scenario_config = input_data.get('scenario_config', {})
    default_resolution = scenario_config.get('resolution', 10.0)
    default_near_spacing = scenario_config.get('default_near_spacing', 2.0)

    # max_area for an equilateral triangle of side h: h² * sqrt(3) / 4
    def _area_for_spacing(h):
        return (h ** 2) * (_math.sqrt(3) / 4)

    regions = []

    for feature in input_data['breakline']['features']:
        props = feature.get('properties') or {}
        geom = feature.get('geometry')
        if not geom:
            continue

        h_near = props.get('near_spacing') or default_near_spacing
        h_near = float(h_near)
        h_far = float(default_resolution)

        try:
            line = _shape(geom)
        except Exception:
            logger.warning(f"make_breaklines: could not parse geometry for feature {feature.get('id')}")
            continue

        # Build buffer rings at doubling distances: h_near, 2h, 4h, ...
        # Stop when buffer distance exceeds h_far (the scenario resolution).
        # Canonical ordering: process rings from outermost inward so inner
        # rings (smaller area) override outer ones in Triangle's pick.
        ring_distances = []
        d = h_near
        while d < h_far:
            ring_distances.append(d)
            d *= 2

        if not ring_distances:
            continue

        # Sort innermost first (smallest buffer = finest mesh); compute each
        # ring as buffer(d).difference(buffer(d/2)) so we get annular rings.
        # Register each ring with max_area for spacing h=d (the outer edge
        # of the ring). Fine inner rings override coarser outer ones because
        # Triangle uses the SMALLEST max_area constraint for any point.
        ring_distances_sorted = sorted(ring_distances)  # [2, 4, 8, 16]

        inner_poly = None
        for dist in ring_distances_sorted:
            current_poly = line.buffer(dist)
            if current_poly.is_empty:
                continue
            ring_geom = current_poly if inner_poly is None else current_poly.difference(inner_poly)
            inner_poly = current_poly

            # h for this ring = the buffer distance
            h = dist
            max_area = _area_for_spacing(h)
            ring_coords = _ring_to_coords(ring_geom)
            for coords in ring_coords:
                regions.append((coords, max_area))

    return regions


def _ring_to_coords(geom):
    """Extract outer rings from a shapely geometry as lists of [x, y] pairs."""
    if geom.is_empty:
        return []
    if geom.geom_type == 'MultiPolygon':
        polys = list(geom.geoms)
    elif geom.geom_type == 'Polygon':
        polys = [geom]
    else:
        return []
    result = []
    for poly in polys:
        coords = [list(c) for c in poly.exterior.coords]
        if coords:
            result.append(coords)
    return result


def make_interior_holes_and_tags(input_data):
    """Build interior mesh holes for Reflective buildings.

    ADR-4 / TASK-1270 routing:
      Reflective → interior mesh hole with reflective wall tags.
                   Sliver-merge applied first (port of run_anuga 5604fc1):
                   shapely unary_union merges adjacent/shared-vertex buildings
                   so Triangle never sees coincident edges that produce
                   near-zero-area (~1e-9 m²) triangles forcing sub-µs CFL.
      Mannings   → friction zone only; skipped here.
      Raised     → post-mesh elevation; skipped here.
    """
    raw_polys = []
    if input_data.get('building'):
        for building in input_data['building']['features']:
            method = building.get('properties', {}).get('method')
            if method == 'Reflective':
                raw_polys.append(_extract_polygon_outer_ring(building.get('geometry')))
            elif method in ('Mannings', 'Raised'):
                pass  # handled elsewhere
            else:
                if method is not None:
                    logger.error(f"Unknown building method: {method!r} — skipping")

    if not raw_polys:
        return None, None

    # Sliver-merge (ported from run_anuga 5604fc1): adjacent buildings that
    # share vertices or edges produce near-zero-area triangles when passed as
    # separate holes to Triangle. Merge them first with shapely unary_union;
    # simplify(0.01) removes sub-centimetre artefacts at shared boundary
    # vertices. For Merewether: 60 buildings → 57 merged, min edge 1.074m.
    try:
        from shapely.geometry import Polygon as _ShapelyPolygon
        from shapely.ops import unary_union as _unary_union
        shapely_polys = [_ShapelyPolygon(c) for c in raw_polys]
        merged = _unary_union(shapely_polys)
        geoms = list(merged.geoms) if merged.geom_type == 'MultiPolygon' else [merged]
        merged_polys = []
        for geom in geoms:
            simplified = geom.simplify(0.01, preserve_topology=True)
            merged_polys.append(list(simplified.exterior.coords))
        logger.critical(
            f"make_interior_holes_and_tags: {len(raw_polys)} raw polys → "
            f"{len(merged_polys)} merged holes (sliver-merge applied)"
        )
    except ImportError:
        logger.warning("shapely not available — sliver-merge skipped; slivers may cause CFL issues")
        merged_polys = raw_polys

    interior_holes = []
    hole_tags = []
    for coords in merged_polys:
        interior_holes.append(coords)
        hole_tags.append({'reflective': list(range(len(coords)))})
    return interior_holes, hole_tags


def assert_raster_has_no_nodata_inside_boundary(raster_path, boundary_polygon, *, quantity_name):
    """Pre-flight guard: raise a clear error if a raster has nodata cells inside the model boundary.

    ANUGA seats elevation/friction values onto mesh centroids via
    ``composite_quantity_setting_function(..., nan_treatment='exception')``. If
    any sample point lands on a nodata cell, ANUGA raises an opaque exception
    deep inside ``composite_quantity_setting_function`` mid-build, with no hint
    that the cause is a data gap in the input raster. This function runs the
    same check up-front, on rank 0, before the set_quantity calls, and raises a
    message that names the raster, the count of offending cells, and the fix.

    We deliberately KEEP ``nan_treatment='exception'`` everywhere (we never want
    to silently fabricate a bed/friction value); this guard simply surfaces the
    failure earlier and more clearly.

    Nodata detection: a cell is "nodata" if it equals the raster's declared
    nodata tag (e.g. the TASK-1136 standard ``-9999``) OR is NaN. Both are
    handled because GeoTIFFs in the wild use either convention. If the raster
    declares NO nodata value, there is nothing to check and we return (pass) —
    a stray NaN with no declared nodata is left for ANUGA to surface.

    Inside-boundary test: the boundary polygon is rasterised onto the raster's
    own grid/transform via ``rasterio.features.geometry_mask`` (vectorised, one
    pass — far cheaper than a per-cell shapely point-in-polygon test), then
    intersected with the nodata mask.

    Parameters
    ----------
    raster_path : str
        Path to the elevation or friction GeoTIFF (in the raster's projected CRS).
    boundary_polygon : list
        Flat list of ``[x, y]`` vertices for the model boundary, in the raster's
        projected CRS (``input_data['boundary_polygon']``). A no-op if empty.
    quantity_name : str
        Keyword-only label ('elevation' or 'friction') used in the error message.

    Raises
    ------
    ValueError
        If one or more nodata cells fall inside the model boundary.
    """
    if not boundary_polygon:
        # No boundary to test against — nothing this guard can assert.
        return
    rasterio = import_optional("rasterio")
    features = import_optional("rasterio.features")
    numpy = import_optional("numpy")

    with rasterio.open(raster_path) as dataset:
        band = dataset.read(1)
        nodata_value = dataset.nodata
        transform = dataset.transform
        out_shape = (dataset.height, dataset.width)

    # NaN is always treated as nodata. A finite declared nodata tag (e.g. -9999)
    # is matched exactly. If neither applies, there is nothing to flag.
    nodata_mask = numpy.isnan(band)
    if nodata_value is not None and not numpy.isnan(nodata_value):
        nodata_mask = nodata_mask | (band == nodata_value)
    # No nodata cells (no declared tag and no NaN, or a declared tag that no
    # cell matches) — nothing to check.
    if not nodata_mask.any():
        return

    # Close the ring so shapely/rasterio treats it as a polygon, not a line.
    ring = [tuple(point) for point in boundary_polygon]
    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]
    boundary_geometry = {'type': 'Polygon', 'coordinates': [ring]}

    # geometry_mask returns True OUTSIDE the geometry by default (invert=False),
    # so cells inside the boundary are where the mask is False.
    outside_mask = features.geometry_mask(
        [boundary_geometry],
        out_shape=out_shape,
        transform=transform,
        invert=False,
        all_touched=True,
    )
    inside_mask = ~outside_mask
    offending = nodata_mask & inside_mask
    offending_count = int(offending.sum())
    if offending_count > 0:
        raise ValueError(
            f"{quantity_name} raster '{raster_path}' has {offending_count} nodata "
            f"cells inside the model boundary; fill the data gaps "
            f"(e.g. gdal_fillnodata) or reselect the terrain extent. "
            f"ANUGA cannot seat a bed/friction value there."
        )


def compute_mesh_qa(anuga_mesh):
    """Compute mesh-quality metrics from an ANUGA mesh object.

    Returns a dict with:
      triangle_count   — true element count (after W1.1 len() fix)
      node_count       — vertex count
      min_angle_deg    — minimum interior angle across all triangles (degrees)
      max_angle_deg    — maximum interior angle across all triangles (degrees)
      sliver_count     — triangles with any angle < SLIVER_ANGLE_THRESHOLD_DEG
      aspect_ratio_max — maximum ratio of longest to shortest edge per triangle
      duplicate_node_count — number of vertices duplicated (same x, y)
      has_degenerate_triangles — True if any triangle has zero or near-zero area
      inradius_min_m / inradius_median_m — 2*area/perimeter across triangles

    All numeric fields default to 0 / False when the mesh has no triangles, so
    callers never need to guard for None.

    This function is anuga-independent: it reads tri_mesh.vertices and
    tri_mesh.triangles (plain numpy arrays) and does all work with numpy.
    """
    numpy = import_optional("numpy")
    SLIVER_ANGLE_THRESHOLD_DEG = 10.0  # leading CFL-risk indicator

    vertices = anuga_mesh.tri_mesh.vertices   # (N, 2) float
    triangles = anuga_mesh.tri_mesh.triangles  # (M, 3) int

    n_triangles = len(triangles)
    n_nodes = len(vertices)

    if n_triangles == 0:
        return {
            'triangle_count': 0,
            'node_count': n_nodes,
            'min_angle_deg': 0.0,
            'max_angle_deg': 0.0,
            'sliver_count': 0,
            'aspect_ratio_max': 0.0,
            'duplicate_node_count': 0,
            'has_degenerate_triangles': False,
            # W3 (TASK-1923) — area metrics
            'min_triangle_area': 0.0,
            'area_histogram': [],
            # TASK-3374 (epic 3370) — inradius metrics
            'inradius_min_m': 0.0,
            'inradius_median_m': 0.0,
        }

    # Gather vertex coordinates for each triangle corner
    v0 = vertices[triangles[:, 0]]  # (M, 2)
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]

    # Edge vectors
    e0 = v1 - v0  # opposite corner v2
    e1 = v2 - v1  # opposite corner v0
    e2 = v0 - v2  # opposite corner v1

    # Edge lengths
    l0 = numpy.linalg.norm(e0, axis=1)
    l1 = numpy.linalg.norm(e1, axis=1)
    l2 = numpy.linalg.norm(e2, axis=1)

    # Degenerate triangles: any edge length near zero
    EPS = 1e-10
    has_degenerate = bool(numpy.any((l0 < EPS) | (l1 < EPS) | (l2 < EPS)))

    # Interior angles via law of cosines (clamp for numerical safety)
    def _safe_angle(a, b, c):
        """Angle at vertex opposite side c, given side lengths a, b, c."""
        denom = 2.0 * a * b
        safe_denom = numpy.where(denom < EPS, EPS, denom)
        cos_val = numpy.clip((a**2 + b**2 - c**2) / safe_denom, -1.0, 1.0)
        return numpy.degrees(numpy.arccos(cos_val))

    # angle at v0 (between edges e2 and e0, opposite edge l1)
    ang0 = _safe_angle(l2, l0, l1)
    # angle at v1 (between edges e0 and e1, opposite edge l2)
    ang1 = _safe_angle(l0, l1, l2)
    # angle at v2 (between edges e1 and e2, opposite edge l0)
    ang2 = _safe_angle(l1, l2, l0)

    all_angles = numpy.concatenate([ang0, ang1, ang2])

    min_angle = float(numpy.min(all_angles))
    max_angle = float(numpy.max(all_angles))

    # Per-triangle minimum angle
    per_tri_min_angle = numpy.minimum(numpy.minimum(ang0, ang1), ang2)
    sliver_count = int(numpy.sum(per_tri_min_angle < SLIVER_ANGLE_THRESHOLD_DEG))

    # Aspect ratio: longest / shortest edge per triangle
    edge_max = numpy.maximum(numpy.maximum(l0, l1), l2)
    edge_min = numpy.minimum(numpy.minimum(l0, l1), l2)
    safe_min = numpy.where(edge_min < EPS, EPS, edge_min)
    aspect_ratios = edge_max / safe_min
    aspect_ratio_max = float(numpy.max(aspect_ratios))

    # Duplicate nodes: round to 3 decimal places (millimetre precision)
    rounded = numpy.round(vertices, 3)
    unique_rows = numpy.unique(rounded, axis=0)
    duplicate_node_count = int(n_nodes - len(unique_rows))

    # Triangle areas via 2-D cross product (exact for flat triangles).
    # area = 0.5 * |e0 × e2| = 0.5 * |e0x*e2y - e0y*e2x|
    cross = numpy.abs(e0[:, 0] * (-e2[:, 1]) - e0[:, 1] * (-e2[:, 0]))
    areas = 0.5 * cross
    min_triangle_area = float(numpy.min(areas))

    # TASK-3374 (epic 3370) — inradius = 2 * area / perimeter, from the edge
    # lengths and areas already computed above. Degenerate triangles give 0.
    perimeters = l0 + l1 + l2
    inradii = 2.0 * areas / numpy.where(perimeters < EPS, EPS, perimeters)
    inradius_min_m = float(numpy.min(inradii))
    inradius_median_m = float(numpy.median(inradii))

    # Log-spaced area histogram over 7+ decades (min_area – 10 M m²).
    # Edges span from 10x below the observed minimum up to 10 M m² so ALL
    # triangles fall within the first/last bin (no under- or overflow losses).
    # We clamp to a floor of 1e-3 m² to avoid log10(0) on degenerate meshes.
    _area_floor = max(float(min_triangle_area) * 0.1, 1e-3)
    HIST_HI = 1.0e7    # upper bound (m²), > MAX_TRIANGLE_AREA 10 M m²
    N_BINS = 22        # 22 edges → 21 log-spaced bins
    log_edges = numpy.logspace(
        numpy.log10(_area_floor), numpy.log10(HIST_HI), N_BINS
    )
    # Clamp areas into [log_edges[0], log_edges[-1]] so np.histogram counts all.
    clamped = numpy.clip(areas, log_edges[0], log_edges[-1] * (1 - 1e-12))
    counts, _ = numpy.histogram(clamped, bins=log_edges)
    area_histogram = [
        {
            "bin_lo": round(float(log_edges[i]), 4),
            "bin_hi": round(float(log_edges[i + 1]), 4),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    return {
        'triangle_count': n_triangles,
        'node_count': n_nodes,
        'min_angle_deg': round(min_angle, 2),
        'max_angle_deg': round(max_angle, 2),
        'sliver_count': sliver_count,
        'aspect_ratio_max': round(aspect_ratio_max, 2),
        'duplicate_node_count': duplicate_node_count,
        'has_degenerate_triangles': has_degenerate,
        # W3 (TASK-1923) — area metrics
        'min_triangle_area': round(min_triangle_area, 4),
        'area_histogram': area_histogram,
        # TASK-3374 (epic 3370) — inradius metrics
        'inradius_min_m': round(inradius_min_m, 4),
        'inradius_median_m': round(inradius_median_m, 4),
    }


def extract_boundary_condition_types(domain) -> list:
    """Return the SORTED unique set of boundary-condition type names in use.

    ``domain.boundary`` is a dict mapping ``(edge_index, ...)`` segment keys
    to type-name strings (e.g. ``"exterior"``, ``"Reflective"``, ``"Time"``).
    Returns a sorted list so the value is stable for corpus grouping.

    W3 (TASK-1923).
    """
    try:
        bc_values = domain.boundary.values()
        return sorted(set(str(v) for v in bc_values))
    except Exception:
        return []
