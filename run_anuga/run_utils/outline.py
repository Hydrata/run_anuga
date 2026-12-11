import logging
import math

from run_anuga._imports import import_optional
from run_anuga._logging import install_mname_filter

logger = logging.getLogger(__name__)
install_mname_filter(logger)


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
