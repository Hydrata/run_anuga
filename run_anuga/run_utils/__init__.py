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


def is_dir_check(path):
    if os.path.isdir(path):
        return path
    else:
        raise argparse.ArgumentTypeError(f"readable_dir:{path} is not a valid path")


# TASK-3586: new input key -> the key a pre-rename package used for the same file.
LEGACY_INPUT_KEYS = {'building': 'structure'}


def _load_input_file(input_data, package_dir, data_type, filename):
    """Read inputs/<filename> into input_data[data_type] (+ its _filename) when present."""
    if not filename:
        return
    filepath = os.path.join(package_dir, f"inputs/{filename}")
    if os.path.isfile(filepath):
        input_data[f'{data_type}_filename'] = filepath
        with open(filepath) as f:
            input_data[data_type] = json.load(f)


def _load_package_data(package_dir):
    """Load and validate scenario config + input files. Pure Python, no geo deps."""
    if not os.path.isfile(os.path.join(package_dir, 'scenario.json')):
        raise FileNotFoundError(f'Could not find "scenario.json" in {package_dir}')

    input_data = dict()
    with open(os.path.join(package_dir, 'scenario.json')) as f:
        input_data['scenario_config'] = json.load(f)
    # TASK-3638: refuse a package needing a capability this runner lacks BEFORE
    # anything else — validation below only warns, and unknown keys are dropped.
    requires = check_required_capabilities(input_data['scenario_config'])
    try:
        ScenarioConfig.model_validate(input_data['scenario_config'])
    except Exception as e:
        logger.warning(f"Scenario validation: {e}")
    project_id = input_data['scenario_config'].get('project')
    scenario_id = input_data['scenario_config'].get('id')
    run_id = input_data['scenario_config'].get('run_id')
    input_data['run_label'] = f"run_{project_id}_{scenario_id}_{run_id}"
    input_data['output_directory'] = os.path.join(package_dir, f'outputs_{project_id}_{scenario_id}_{run_id}')
    input_data['mesh_filepath'] = f"{input_data['output_directory']}/run_{project_id}_{scenario_id}_{run_id}.msh"
    Path(input_data['output_directory']).mkdir(parents=True, exist_ok=True)
    input_data['checkpoint_directory'] = f"{input_data['output_directory']}/checkpoints/"
    Path(input_data['checkpoint_directory']).mkdir(parents=True, exist_ok=True)

    input_data['boundary_filename'] = os.path.join(package_dir, f"inputs/{input_data['scenario_config'].get('boundary')}")
    with open(input_data['boundary_filename']) as f:
        input_data['boundary'] = json.load(f)

    data_types = [
        'friction',
        'inflow',
        'rainfall',
        'building',
        'mesh_region',
        'network',
        'catchment',
        'nodes',
        'links',
        'breakline',  # TASK-1271 W4.3 — breaklines for mesh edge conformance
        'culvert',  # TASK-3638 (epic 3585) — hydraulic structures
    ]
    for data_type in data_types:
        _load_input_file(input_data, package_dir, data_type, input_data['scenario_config'].get(data_type))

    # TASK-3638: a package that requires culverts must carry them — never run
    # without a culvert the user drew. Parsing fills the D10 defaults and
    # refuses malformed features with a plain message.
    if CULVERT_CAPABILITY in requires and not input_data.get('culvert'):
        raise CulvertBuildError(
            "scenario.json requires 'culvert' but the package has no culvert layer file "
            f"(culvert = {input_data['scenario_config'].get('culvert')!r})"
        )
    input_data['culverts'] = load_culverts(input_data.get('culvert'))

    # TASK-3586: the building-footprint layer was called 'structure' before the
    # rename. A package built pre-rename (stored on S3 / a run directory) still
    # carries the file under that key; read it as 'building' so holes, Mannings
    # patches and Raised heights are identical for both keys.
    for new_key, legacy_key in LEGACY_INPUT_KEYS.items():
        legacy_filename = input_data['scenario_config'].get(legacy_key)
        if new_key not in input_data and legacy_filename:
            logger.warning(
                f"scenario.json uses the legacy '{legacy_key}' key for the {new_key} layer "
                f"({legacy_filename}); reading it as '{new_key}'"
            )
            _load_input_file(input_data, package_dir, new_key, legacy_filename)
        # Deprecated read alias (remove with TASK-3587): a web box still on a
        # pre-rename hydrata reads the layer as input_data['structure']. The
        # same object, so nothing downstream sees two inputs.
        if new_key in input_data:
            input_data[legacy_key] = input_data[new_key]

    elevation_filepath = os.path.join(package_dir, f"inputs/{input_data['scenario_config'].get('elevation')}")
    if input_data['scenario_config'].get('elevation') and os.path.isfile(elevation_filepath):
        input_data['elevation_filename'] = elevation_filepath

    friction_raster_filepath = os.path.join(package_dir, f"inputs/{input_data['scenario_config'].get('friction_raster')}")
    if input_data['scenario_config'].get('friction_raster') and os.path.isfile(friction_raster_filepath):
        input_data['friction_raster_filename'] = friction_raster_filepath

    if input_data['scenario_config'].get('resolution'):
        input_data['resolution'] = input_data['scenario_config'].get('resolution')

    return input_data


def setup_input_data(package_dir):
    """Full setup — requires geo deps for boundary processing."""
    input_data = _load_package_data(package_dir)

    if len(input_data['boundary'].get('features')) == 0:
        raise AttributeError('No boundary features found')
    boundary_polygon, boundary_tags = create_boundary_polygon_from_boundaries(
        input_data['boundary']
    )
    if len(boundary_polygon) == 0 or len(boundary_tags) == 0:
        raise AttributeError('No boundary data found')
    input_data['boundary_polygon'] = boundary_polygon
    input_data['boundary_tags'] = boundary_tags
    # TASK-3638: culvert ends must sit inside the model and outside Reflective
    # buildings — checked before the (expensive) mesh build.
    check_culvert_placement(input_data.get('culverts'), boundary_polygon, input_data.get('building'))
    return input_data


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


def correction_for_polar_quadrants(base, height):
    result = 0
    result = 0 if base > 0 and height > 0 else result
    result = math.pi if base < 0 and height > 0 else result
    result = math.pi if base < 0 and height < 0 else result
    result = 2 * math.pi if base > 0 and height < 0 else result
    return result


def lookup_boundary_tag(index, boundary_tags):
    for key in boundary_tags.keys():
        if index in boundary_tags[key]:
            return key


def _flatten_line_coordinates(geometry):
    """
    Return a flat list of [x, y] points from a LineString or MultiLineString
    GeoJSON geometry. PostGIS / GeoServer normalises every boundary feature
    to MultiLineString regardless of input — even when the source file is
    LineString — so this helper has to handle both. For MultiLineString with
    a single ring we flatten one level; for true multi-rings we concatenate.
    (The domain outline does NOT use this helper: it chains each part
    separately, see create_boundary_polygon_from_boundaries.)

    Returns [] for missing or empty coordinates; the debug log surfaces
    data-quality issues without aborting the simulation.
    """
    raw_coords = geometry.get('coordinates')
    coords = raw_coords or []
    gtype = geometry.get('type')
    if not coords:
        logger.debug(
            "_flatten_line_coordinates: empty/missing coordinates "
            "(type=%r, raw=%r); returning []",
            gtype, raw_coords,
        )
        return []
    if gtype == 'MultiLineString':
        return [pt for line in coords for pt in line]
    if gtype != 'LineString':
        logger.debug(
            "_flatten_line_coordinates: unsupported geometry type %r; "
            "returning coordinates as-is",
            gtype,
        )
    return coords


def _extract_polygon_outer_ring(geometry):
    """
    Return the 2-D outer ring of a Polygon or MultiPolygon GeoJSON geometry.
    The BE can serialise the same polygon-shaped feature as either Polygon
    or MultiPolygon depending on storage and round-trip path, so ANUGA-side
    callers (set_quantity, Polygonal_rate_operator, shapely.Polygon,
    gdalwarp -cutline) must accept both shapes — they all want an (N, 2)
    list of vertices, not a (1, N, 2) list-of-polygons.
    For MultiPolygon with multiple sub-polygons, the first sub-polygon's
    outer ring is returned and a warning is logged. Inner rings (holes)
    inside the first sub-polygon are also dropped, matching the previous
    Polygon-only behaviour which only ever consumed coordinates[0].

    Returns [] for missing or empty coordinates; the debug log surfaces
    data-quality issues without aborting the simulation.
    """
    raw_coords = geometry.get('coordinates')
    coords = raw_coords or []
    gtype = geometry.get('type')
    if not coords:
        logger.debug(
            "_extract_polygon_outer_ring: empty/missing coordinates "
            "(type=%r, raw=%r); returning []",
            gtype, raw_coords,
        )
        return []
    if gtype == 'MultiPolygon':
        if len(coords) > 1:
            logger.warning(
                "MultiPolygon with %d sub-polygons; only the first will be used",
                len(coords),
            )
        return coords[0][0] if coords[0] else []
    if gtype != 'Polygon':
        logger.debug(
            "_extract_polygon_outer_ring: unsupported geometry type %r; "
            "falling through to coords[0]",
            gtype,
        )
    return coords[0]


# TASK-3457 (epic 3456): stable error prefixes. hydrata matches on these
# (pre-build 422 guard + Run.user_message), so keep them byte-identical.
NO_EXTERNAL_BOUNDARY_ERROR = (
    "create_boundary_polygon_from_boundaries: no valid External-location boundary coordinates found"
)
OUTLINE_GAP_ERROR = 'Boundary lines do not join up:'
OUTLINE_INVALID_ERROR = 'Boundary outline is not a valid area:'
OUTLINE_DUPLICATE_ERROR = 'Boundary lines conflict:'
FEATURE_OUTSIDE_ERROR = 'Feature is outside the model area:'

# Line ends closer than this are the same corner (merged); any farther apart
# is a gap, and only ONE gap (the closing edge) is allowed.
OUTLINE_SNAP_METRES = 1.0


def _outline_parts(boundaries_geojson):
    """Every LineString part of every External feature, as
    ``{'fid', 'tag', 'pts'}`` with consecutive repeated vertices dropped and
    parts of fewer than 2 distinct vertices ignored."""
    parts = []
    for n, feature in enumerate(boundaries_geojson.get('features') or []):
        properties = feature.get('properties') or {}
        if properties.get('location') != 'External':
            continue
        geometry = feature.get('geometry') or {}
        coords = geometry.get('coordinates') or []
        if geometry.get('type') == 'MultiLineString':
            lines = coords
        elif geometry.get('type') == 'LineString':
            lines = [coords]
        else:
            lines = []
        fid = feature.get('id')
        fid = f"boundary feature #{n}" if fid is None else str(fid)
        for line in lines:
            pts = []
            for point in line or []:
                q = (float(point[0]), float(point[1]))
                if not pts or q != pts[-1]:
                    pts.append(q)
            if len(pts) >= 2:
                parts.append({'fid': fid, 'tag': properties.get('boundary'), 'pts': pts})
    return parts


def _feature_list(ids):
    ids = sorted(set(ids))
    noun = 'boundary feature' if len(ids) == 1 else 'boundary features'
    return f"{noun} {', '.join(ids)}"


def _canonical_outline_parts(parts):
    """Drop exact duplicates (same vertices either direction; differing types
    raise), store each part in its lexicographically smaller direction and
    sort, so nothing downstream sees feature order or drawn direction."""
    seen = {}
    for part in parts:
        key = min(tuple(part['pts']), tuple(reversed(part['pts'])))
        if key in seen:
            if seen[key]['tag'] != part['tag']:
                a, b = sorted([seen[key]['fid'], part['fid']])
                ta, tb = sorted([str(seen[key]['tag']), str(part['tag'])])
                raise ValueError(
                    f"{OUTLINE_DUPLICATE_ERROR} boundary features {a} and {b} are the same line "
                    f"with different boundary types ({ta} and {tb})."
                )
            # keep the smallest id so later messages do not depend on feature order
            seen[key]['fid'] = min(seen[key]['fid'], part['fid'])
            continue
        seen[key] = {'fid': part['fid'], 'tag': part['tag'], 'pts': list(key)}
    return sorted(seen.values(), key=lambda p: (p['pts'], str(p['tag'])))


def _chain_outline_parts(parts):
    """Greedy end-to-end chain as ``[(part index, reversed?)]``, starting at the
    endpoint whose nearest endpoint on another part is farthest (a free end of
    an open outline); every tie goes to canonical order."""
    ends = [(i, e, parts[i]['pts'][-e]) for i in range(len(parts)) for e in (0, 1)]

    def nearest_other(i, point):
        return min((math.dist(point, q) for j, _, q in ends if j != i), default=math.inf)

    si, se, _ = max(ends, key=lambda t: (nearest_other(t[0], t[2]), -t[0], -t[1]))
    chain, used = [(si, se == 1)], {si}
    tail = parts[si]['pts'][se - 1]
    while len(used) < len(parts):
        _, j, e = min((math.dist(tail, q), j, e) for j, e, q in ends if j not in used)
        chain.append((j, e == 1))
        used.add(j)
        tail = parts[j]['pts'][e - 1]
    return chain


def _oriented_pts(parts, link):
    index, is_reversed = link
    return parts[index]['pts'][::-1] if is_reversed else parts[index]['pts']


def _chain_joins(parts, chain):
    """joins[k] = gap from chain[k]'s tail to chain[k+1]'s head; the last
    entry is the closing edge."""
    m = len(chain)
    return [math.dist(_oriented_pts(parts, chain[k])[-1], _oriented_pts(parts, chain[(k + 1) % m])[0])
            for k in range(m)]


def _emit_ring(parts, chain):
    """Ring vertices + per-vertex tag (vertex i owns segment i -> i+1). A merged
    join's shared vertex owns the INCOMING line's first segment; the closing
    edge belongs to the last line (the line it leaves)."""
    ring, vertex_tags = [], []
    for k, link in enumerate(chain):
        pts, tag = _oriented_pts(parts, link), parts[link[0]]['tag']
        if k and math.dist(ring[-1], pts[0]) <= OUTLINE_SNAP_METRES:
            vertex_tags[-1] = tag
            pts = pts[1:]
        ring.extend(pts)
        vertex_tags.extend([tag] * len(pts))
    if len(ring) > 1 and math.dist(ring[-1], ring[0]) <= OUTLINE_SNAP_METRES:
        ring.pop()
        vertex_tags.pop()
    return ring, vertex_tags


def _ring_signed_area(ring):
    n = len(ring)
    return 0.5 * sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]
                     for i in range(n))


def create_boundary_polygon_from_boundaries(boundaries_geojson):
    """Build the domain outline from the External boundary lines.

    TASK-3457 (epic 3456): the outline is what the user drew. The lines are
    CHAINED end to end by a deterministic rule, so neither feature order (PostGIS
    heap order — no ORDER BY upstream) nor drawn direction changes the result.
    This replaces the polar-angle sort (55db820), which built a different
    polygon for outlines not star-shaped from the bbox centre (run 1574).

    Returns ``(ring, tags)``: ``ring`` is an OPEN clockwise simple list of
    ``[x, y]``; ``tags`` is ``{boundary: [segment-start indices]}`` covering every
    segment once. ``crs`` is not read (optional).

    Raises ValueError: the legacy no-External text (unchanged), or a sentence
    starting with OUTLINE_DUPLICATE_ERROR / OUTLINE_GAP_ERROR /
    OUTLINE_INVALID_ERROR naming the feature ids.
    """
    shapely_geometry = import_optional("shapely.geometry")
    parts = _outline_parts(boundaries_geojson)
    if not parts:
        raise ValueError(NO_EXTERNAL_BOUNDARY_ERROR)
    parts = _canonical_outline_parts(parts)
    chain = _chain_outline_parts(parts)

    # The single largest join becomes the closing edge (ties keep the current one).
    joins = _chain_joins(parts, chain)
    k = max(range(len(joins)), key=lambda i: (joins[i], i == len(joins) - 1))
    if k != len(joins) - 1:
        chain = chain[k + 1:] + chain[:k + 1]
        joins = _chain_joins(parts, chain)

    bad = sorted(
        ((joins[i], *sorted([parts[chain[i][0]]['fid'], parts[chain[i + 1][0]]['fid']]))
         for i in range(len(chain) - 1) if joins[i] > OUTLINE_SNAP_METRES),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    if bad:
        gaps = ', and '.join(
            f"a {gap:.1f} m gap between "
            + (f"two parts of boundary feature {a}" if a == b else f"boundary features {a} and {b}")
            for gap, a, b in bad
        )
        raise ValueError(
            f"{OUTLINE_GAP_ERROR} there is {gaps}. Only one gap (the closing edge) is allowed; "
            f"every other line end must meet the next line within {OUTLINE_SNAP_METRES:g} m."
        )

    ring, vertex_tags = _emit_ring(parts, chain)
    if len(ring) >= 3 and _ring_signed_area(ring) > 0:
        # Anticlockwise: reverse the CHAIN and re-emit, so tags are re-derived
        # for the new direction (the closing edge keeps the line it leaves).
        chain = [(index, not is_reversed) for index, is_reversed in reversed(chain)]
        ring, vertex_tags = _emit_ring(parts, chain)

    drawn_by = _feature_list(p['fid'] for p in parts)
    if len(ring) < 3:
        raise ValueError(
            f"{OUTLINE_INVALID_ERROR} the outline drawn by {drawn_by} has fewer than 3 distinct corners."
        )
    if not shapely_geometry.LineString(ring + [ring[0]]).is_simple:
        raise ValueError(
            f"{OUTLINE_INVALID_ERROR} the outline drawn by {drawn_by} crosses or touches itself."
        )
    if joins[-1] > OUTLINE_SNAP_METRES:
        logger.info(
            "create_boundary_polygon_from_boundaries: closing edge is %.1f m, tagged %s",
            joins[-1], vertex_tags[-1],
        )

    tags = {}
    for i, tag in enumerate(vertex_tags):
        tags.setdefault(tag, []).append(i)
    return [list(point) for point in ring], tags


def check_water_features_inside_outline(outline, inflow_geojson=None, catchment_geojson=None,
                                        rainfall_geojson=None):
    """TASK-3457 (D4/D10): raise ValueError(FEATURE_OUTSIDE_ERROR ...) when a
    surface inflow or catchment has NO part inside the outline (its interior
    does not meet the outline's interior). Anything that reaches inside passes:
    ANUGA itself uses only the in-domain triangles.

    Geometries are built with the same helpers ``apply_inflows_to_domain``
    hands to ANUGA. Surface inflows whose ``data`` is None are skipped (they are
    skipped at apply time too). Catchments are checked only when there is >= 1
    rainfall feature (the only case they are applied).

    Pure: needs no ANUGA domain (hydrata's pre-build guard calls it).
    """
    shapely_geometry = import_optional("shapely.geometry")
    LineString, Polygon = shapely_geometry.LineString, shapely_geometry.Polygon

    def _features(geojson):
        return (geojson or {}).get('features') or []

    def _fid(feature, n):
        return f"#{n}" if feature.get('id') is None else str(feature.get('id'))

    candidates = []
    for n, feature in enumerate(_features(inflow_geojson)):
        if (feature.get('properties') or {}).get('data') is None:
            continue
        coords = _flatten_line_coordinates(feature.get('geometry') or {})
        candidates.append(('surface inflow', _fid(feature, n), coords, LineString, 2))
    if _features(rainfall_geojson):
        for n, feature in enumerate(_features(catchment_geojson)):
            coords = _extract_polygon_outer_ring(feature.get('geometry') or {})
            candidates.append(('catchment', _fid(feature, n), coords, Polygon, 3))
    if not candidates:
        return

    domain = Polygon(outline) if outline and len(outline) >= 3 else None
    outside = []
    for kind, fid, coords, make, min_points in candidates:
        try:
            geom = make(coords) if len(coords) >= min_points else None
        except Exception as exc:
            raise ValueError(
                f"check_water_features_inside_outline: {kind} {fid} has unreadable geometry "
                f"({exc}); expected a flat list of [x, y] points."
            ) from exc
        if domain is None or geom is None or not geom.relate_pattern(domain, 'T********'):
            outside.append((kind == 'catchment', fid, kind))
    if outside:
        names = ', '.join(f"{kind} {fid}" for _, fid, kind in sorted(outside))
        verb = 'has' if len(outside) == 1 else 'have'
        raise ValueError(f"{FEATURE_OUTSIDE_ERROR} {names} {verb} no part inside the boundary outline.")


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


def burn_buildings_into_raster(buildings_filename, raster_filename, backup=True):
    if backup:
        shutil.copyfile(raster_filename, f"{raster_filename[:-4]}_original.tif")
    output = subprocess.run(["gdal_rasterize", "-burn", str(defaults.BUILDING_BURN_HEIGHT_M), "-add", buildings_filename, raster_filename], capture_output=True, universal_newlines=True)
    print(output)
    if output.returncode != 0:
        raise RuntimeError(output.stderr)
    return True


def make_shp_from_polygon(boundary_polygon, epsg_code, shapefilepath):
    ogr = import_optional("osgeo.ogr")
    osr = import_optional("osgeo.osr")
    boundary_ring_geom = ogr.Geometry(ogr.wkbLinearRing)
    for point in boundary_polygon:
        boundary_ring_geom.AddPoint(point[0], point[1])
    boundary_ring_geom.AddPoint(boundary_polygon[0][0], boundary_polygon[0][1])
    boundary_polygon_geom = ogr.Geometry(ogr.wkbPolygon)
    boundary_polygon_geom.AddGeometry(boundary_ring_geom)
    logger.critical(f"{boundary_polygon_geom=}")

    driver = ogr.GetDriverByName("ESRI Shapefile")
    ds = driver.CreateDataSource(shapefilepath)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg_code)
    layer = ds.CreateLayer("mesh_region", srs, ogr.wkbPolygon)
    id_field = ogr.FieldDefn("id", ogr.OFTInteger)
    layer.CreateField(id_field)
    feature_defn = layer.GetLayerDefn()
    feature = ogr.Feature(feature_defn)
    feature.SetGeometry(boundary_polygon_geom)
    feature.SetField("id", 1)
    layer.CreateFeature(feature)
    feature = None
    ds = None


def snap_links_to_nodes(package_dir):
    print('snap_links_to_nodes')
    raise NotImplementedError


def calculate_hydrology(package_dir):
    shapely_geometry = import_optional("shapely.geometry")
    Point, Polygon = shapely_geometry.Point, shapely_geometry.Polygon
    prep = import_optional("shapely.prepared").prep
    input_data = setup_input_data(package_dir)

    # prepare Nodes
    node_points = list()
    for node in input_data.get('nodes').get('features'):
        node_point = Point(node.get('geometry').get('coordinates'))
        node_points.append(node_point)

    # assign catchments to nodes
    for index, catchment in enumerate(input_data.get('catchment').get('features')):
        catchment_polygon = prep(Polygon(_extract_polygon_outer_ring(catchment.get('geometry'))))
        node_candidate = list(filter(catchment_polygon.contains, node_points))
        if len(node_candidate) == 0:
            logger.critical(f"Catchment {catchment.get('id')} has no internal node")
            continue
        if len(node_candidate) > 1:
            raise IndexError(f"Catchment {catchment.get('id')} has more than one node")
        print('find', node_candidate)
        node_index = node_points.index(node_candidate[0])
        input_data['catchment']['features'][index]['node_id'] = input_data.get('nodes').get('features')[node_index].get('id')

    rainfall_features = (input_data.get('rainfall') or {}).get('features', []) or []
    if not rainfall_features:
        logger.warning(
            "calculate_hydrology: no rainfall features supplied; "
            "skipping surface_flow_m3_s assignment for catchments"
        )
        return True
    rainfall_steady_state_intensity_mm_hr = float(rainfall_features[0].get('properties').get('data'))
    rainfall_steady_state_intensity_m_s = rainfall_steady_state_intensity_mm_hr * 0.001 / 3600
    for index, catchment in enumerate(input_data.get('catchment').get('features')):
        area_m2 = Polygon(_extract_polygon_outer_ring(catchment.get('geometry'))).area
        input_data['catchment']['features'][index]['surface_flow_m3_s'] = 1.0 * rainfall_steady_state_intensity_m_s * area_m2

    # create surface inflows at catchment nodes
    for index, catchment in enumerate(input_data.get('catchment').get('features')):
        if catchment.get('surface_flow_m3_s'):
            node_id = catchment.get('node_id')
            location = None
            for node in input_data.get('nodes').get('features'):
                if node.get('id') == node_id:
                    location = node.get('geometry').get('coordinates')
            # create an inflow object
            start_point = [location[0] - 10, location[1]]
            end_point = [location[0] + 10, location[1]]
            coordinates = [start_point, end_point]
            inflow_object = make_new_inflow(node_id, coordinates, catchment.get('surface_flow_m3_s'))
            add_inflow_to_file(inflow_object, input_data.get('inflow_filename'))

    return True


def make_new_inflow(inflow_id, coordinates, flow):
    return {
        'type': 'Feature',
        'id': f'inf_16_inflow_01.{inflow_id}',
        'geometry': {
            'type': 'LineString',
            'coordinates': coordinates
        },
        'geometry_name': 'the_geom',
        'properties': {
            'fid': 1,
            'type': 'Surface',
            'data': str(flow),
            'description': None
        }
    }


def add_inflow_to_file(inflow_object, filepath):
    with open(filepath) as f:
        file_contents = json.load(f)
    file_contents['features'].append(inflow_object)
    with open(filepath, 'w') as json_file:
        json.dump(file_contents, json_file)
    return True


def check_coordinates_are_in_polygon(coordinates, polygon):
    """
    TASK-2187 (epic 2147 W2): a caller can hand this a CLOSED RING (e.g. a
    Rainfall Polygon's outer ring mistakenly routed through the Surface-
    inflow geometry path — ``_flatten_line_coordinates`` falls through to
    ``coords`` unchanged for a non-LineString geometry type, ~run_utils.py:
    892) or another nested/GeoJSON-shaped ``coordinates`` list. Passing that
    straight to ``shapely.geometry.Point()`` raises an opaque
    "Point() takes only scalar or 1-size vector arguments" crash that gives
    the operator no idea which feature or file caused it.

    Every entry of ``coordinates`` (after the single-point normalisation
    below) MUST be a flat ``[x, y]`` / ``[x, y, z]`` pair of real numbers —
    exactly what ``_flatten_line_coordinates`` produces for the supported
    LineString/MultiLineString inflow shapes (TASK-1113). Anything else
    raises a CLEAR, named ``ValueError`` instead of either crashing
    opaquely or silently returning False (a silent False would skip
    registering the operator with no signal at all — the same
    never-warn-and-continue guard as the TASK-2155 NaN guard).
    """
    if not coordinates:
        return False
    shapely_geometry = import_optional("shapely.geometry")
    Point, Polygon = shapely_geometry.Point, shapely_geometry.Polygon
    shapely_polgyon = Polygon(polygon)
    if isinstance(coordinates[0], Real):
        coordinates = [coordinates]
    for point in coordinates:
        if not (
            isinstance(point, (list, tuple))
            and len(point) in (2, 3)
            and all(isinstance(c, Real) for c in point)
        ):
            raise ValueError(
                f"check_coordinates_are_in_polygon: expected a flat [x, y] "
                f"point but got {point!r} — coordinates looks like a nested "
                f"ring/polygon was passed where a flat point list was "
                f"expected (full coordinates={coordinates!r})."
            )
        shapely_point = Point(point)
        if not shapely_polgyon.contains(shapely_point):
            return False
    return True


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
