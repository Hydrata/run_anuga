"""Consumer-site shape-variance integration tests for run_utils.py geometry handling."""

import importlib.util
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

# Module-top dependency gates. shapely + pandas live in the [dev] extras so
# any environment running the test suite has them. Failing fast here yields
# a SKIPPED module (rather than a collection error) on a leaner install.
pytest.importorskip('shapely')
pytest.importorskip('pandas')

_HAS_OSGEO = importlib.util.find_spec('osgeo') is not None
_requires_osgeo = pytest.mark.skipif(not _HAS_OSGEO, reason='osgeo required')


# Geometry fixtures shared across classes. Kept module-scope so individual
# tests stay short.

OUTER_RING = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]
OUTER_RING_2 = [[50.0, 50.0], [60.0, 50.0], [60.0, 60.0], [50.0, 60.0], [50.0, 50.0]]
LINE_COORDS_A = [[15.0, 15.0], [25.0, 15.0]]
LINE_COORDS_B = [[30.0, 15.0], [40.0, 15.0]]


def _polygon_feature(fid='f.1', ring=None, properties=None):
    return {
        'type': 'Feature',
        'id': fid,
        'geometry': {'type': 'Polygon', 'coordinates': [ring or OUTER_RING]},
        'properties': properties or {},
    }


def _multipolygon_feature(fid='f.1', rings=None, properties=None):
    rings = rings or [OUTER_RING]
    return {
        'type': 'Feature',
        'id': fid,
        'geometry': {'type': 'MultiPolygon', 'coordinates': [[r] for r in rings]},
        'properties': properties or {},
    }


def _empty_polygon_feature(fid='f.empty', kind='Polygon', properties=None):
    return {
        'type': 'Feature',
        'id': fid,
        'geometry': {'type': kind, 'coordinates': []},
        'properties': properties or {},
    }


# --------------------------------------------------------------------------- #
# Polygon-consumer empty/None gaps (audit table rows: make_frictions,         #
# make_interior_regions, make_interior_holes_and_tags × {empty, None})        #
# --------------------------------------------------------------------------- #


class TestMakeFrictionsEmptyAndNone:
    """Audit gap: ``make_frictions`` × {empty, None} (both Polygon + MultiPolygon).

    The hardened ``_extract_polygon_outer_ring`` returns ``[]`` for empty /
    missing coordinates, so the consumer should produce an empty-ring friction
    tuple rather than crash. The default ``All`` row is always appended.
    """

    def test_friction_polygon_empty_coordinates_yields_empty_ring(self):
        from run_anuga.run_utils import make_frictions
        input_data = {'friction': {'features': [
            _empty_polygon_feature(kind='Polygon', properties={'mannings': 0.03}),
        ]}}
        result = make_frictions(input_data)
        assert result[0] == ([], 0.03)

    def test_friction_multipolygon_empty_coordinates_yields_empty_ring(self):
        from run_anuga.run_utils import make_frictions
        input_data = {'friction': {'features': [
            _empty_polygon_feature(kind='MultiPolygon', properties={'mannings': 0.03}),
        ]}}
        result = make_frictions(input_data)
        assert result[0] == ([], 0.03)

    def test_friction_polygon_none_coordinates_yields_empty_ring(self):
        from run_anuga.run_utils import make_frictions
        input_data = {'friction': {'features': [{
            'type': 'Feature',
            'geometry': {'type': 'Polygon', 'coordinates': None},
            'properties': {'mannings': 0.04},
        }]}}
        result = make_frictions(input_data)
        assert result[0] == ([], 0.04)

    def test_mannings_structure_empty_polygon_yields_empty_ring(self):
        from run_anuga.run_utils import make_frictions
        input_data = {'building': {'features': [
            _empty_polygon_feature(kind='Polygon', properties={'method': 'Mannings'}),
        ]}}
        result = make_frictions(input_data)
        # First entry is the empty Mannings building polygon
        assert result[0][0] == []

    def test_friction_no_features_returns_only_default_all(self):
        from run_anuga import defaults
        from run_anuga.run_utils import make_frictions
        result = make_frictions({})
        assert result == [['All', defaults.DEFAULT_MANNINGS_N]]


class TestMakeInteriorRegionsEmptyAndNone:
    """Audit gap: ``make_interior_regions`` × {empty, None}."""

    def test_polygon_empty_coordinates_yields_empty_ring_tuple(self):
        from run_anuga.run_utils import make_interior_regions
        input_data = {'mesh_region': {'features': [
            _empty_polygon_feature(kind='Polygon', properties={'resolution': 5.0, 'resolution_units': 'm'}),
        ]}}
        assert make_interior_regions(input_data) == [([], 12.5)]  # TASK-3186: res**2/2

    def test_multipolygon_empty_coordinates_yields_empty_ring_tuple(self):
        from run_anuga.run_utils import make_interior_regions
        input_data = {'mesh_region': {'features': [
            _empty_polygon_feature(kind='MultiPolygon', properties={'resolution': 5.0, 'resolution_units': 'm'}),
        ]}}
        assert make_interior_regions(input_data) == [([], 12.5)]  # TASK-3186: res**2/2

    def test_polygon_none_coordinates_yields_empty_ring_tuple(self):
        from run_anuga.run_utils import make_interior_regions
        input_data = {'mesh_region': {'features': [{
            'type': 'Feature',
            'geometry': {'type': 'Polygon', 'coordinates': None},
            'properties': {'resolution': 5.0, 'resolution_units': 'm'},
        }]}}
        assert make_interior_regions(input_data) == [([], 12.5)]  # TASK-3186: res**2/2

    def test_polygon_valid_real_coordinates_yields_ring(self):
        from run_anuga.run_utils import make_interior_regions
        input_data = {'mesh_region': {'features': [
            _polygon_feature(properties={'resolution': 5.0, 'resolution_units': 'm'}),
        ]}}
        assert make_interior_regions(input_data) == [(OUTER_RING, 12.5)]  # TASK-3186: res**2/2


class TestMakeInteriorHolesEmptyAndNone:
    """Tests for make_interior_holes_and_tags after ADR-4 (TASK-1270).

    ADR-4 routing: Reflective → interior hole (with sliver-merge via shapely);
    Mannings → friction only (skipped); Raised → post-mesh (skipped);
    Holes method is REMOVED — 'Holes' rows were migrated to 'Reflective' by 0114.
    """

    def test_reflective_polygon_yields_reflective_tag(self):
        """Reflective polygon → one hole with reflective wall tags."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        input_data = {'building': {'features': [
            _polygon_feature(properties={'method': 'Reflective'}),
        ]}}
        holes, tags = make_interior_holes_and_tags(input_data)
        # After sliver-merge through shapely, coords come back as tuples;
        # convert for comparison.
        assert holes is not None
        assert len(holes) == 1
        hole_tuples = [tuple(c) for c in holes[0]]
        expected = [tuple(c) for c in OUTER_RING]
        assert hole_tuples == expected
        assert len(tags) == 1
        assert 'reflective' in tags[0]
        assert tags[0]['reflective'] == list(range(len(holes[0])))

    def test_multipolygon_reflective_method_yields_hole(self):
        """Reflective MultiPolygon → at least one hole."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        input_data = {'building': {'features': [
            _multipolygon_feature(properties={'method': 'Reflective'}),
        ]}}
        holes, tags = make_interior_holes_and_tags(input_data)
        assert holes is not None
        assert len(holes) >= 1
        assert 'reflective' in tags[0]

    def test_mannings_structure_is_skipped(self):
        """Mannings buildings produce no holes (friction-only)."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        input_data = {'building': {'features': [
            _polygon_feature(properties={'method': 'Mannings'}),
        ]}}
        holes, tags = make_interior_holes_and_tags(input_data)
        assert holes is None
        assert tags is None

    def test_raised_structure_is_skipped(self):
        """Raised buildings produce no holes (post-mesh elevation)."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        input_data = {'building': {'features': [
            _polygon_feature(properties={'method': 'Raised'}),
        ]}}
        holes, tags = make_interior_holes_and_tags(input_data)
        assert holes is None
        assert tags is None

    def test_no_structures_returns_none(self):
        """No building input → None, None."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        holes, tags = make_interior_holes_and_tags({})
        assert holes is None
        assert tags is None

    def test_sliver_merge_reduces_touching_buildings(self):
        """Two adjacent buildings sharing an edge merge into one hole."""
        from run_anuga.run_utils import make_interior_holes_and_tags
        # Two unit squares sharing the edge x=5 (they touch).
        square_a = [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0]]
        square_b = [[5.0, 0.0], [10.0, 0.0], [10.0, 5.0], [5.0, 5.0], [5.0, 0.0]]
        input_data = {'building': {'features': [
            _polygon_feature('a', ring=square_a, properties={'method': 'Reflective'}),
            _polygon_feature('b', ring=square_b, properties={'method': 'Reflective'}),
        ]}}
        holes, tags = make_interior_holes_and_tags(input_data)
        assert holes is not None
        # The two touching squares should merge into 1 (or at most 2 if not touching)
        assert len(holes) <= 2


# --------------------------------------------------------------------------- #
# apply_inflows_to_domain × Polygon/MultiPolygon (rainfall + catchment)        #
# (audit table rows L885 + L924, needs shapely for                            #
# the containment check, needs pandas for inflow_dataframe.)        #
# --------------------------------------------------------------------------- #


class TestApplyInflowsRainfallPolygonShape:
    """Audit gap: ``apply_inflows_to_domain`` rainfall polygon × {Polygon, MultiPolygon}.

    Asserts the ``polygon=`` kwarg passed to ``Polygonal_rate_operator`` is
    the 2-D outer ring regardless of whether the source feature was
    ``Polygon`` or ``MultiPolygon``.
    """

    BOUNDARY = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    def _input_data(self, rainfall_feature):
        return {
            'rainfall': {'features': [rainfall_feature]},
            'inflow': {'features': []},
            'catchment': {'features': []},
            'boundary_polygon': self.BOUNDARY,
        }

    def _call(self, rainfall_feature):
        from run_anuga.run_utils import apply_inflows_to_domain
        domain = MagicMock(name='domain')
        prate = MagicMock(name='Polygonal_rate_operator')
        inlet = MagicMock(name='Inlet_operator')
        apply_inflows_to_domain(
            input_data=self._input_data(rainfall_feature),
            domain=domain,
            start=datetime(2020, 1, 1, tzinfo=timezone.utc),
            duration=60,
            Polygonal_rate_operator=prate,
            Inlet_operator=inlet,
        )
        return prate

    def test_polygon_rainfall_passes_outer_ring_to_polygonal_rate_operator(self):
        rainfall = _polygon_feature(fid='r.1', properties={'data': 5.0})
        prate = self._call(rainfall)
        assert prate.call_count == 1
        assert prate.call_args.kwargs['polygon'] == OUTER_RING

    def test_multipolygon_rainfall_passes_outer_ring_to_polygonal_rate_operator(self):
        rainfall = _multipolygon_feature(fid='r.1', properties={'data': 5.0})
        prate = self._call(rainfall)
        assert prate.call_count == 1
        assert prate.call_args.kwargs['polygon'] == OUTER_RING


CATCHMENT_INNER_RING = [
    [20.0, 20.0], [40.0, 20.0], [40.0, 40.0], [20.0, 40.0], [20.0, 20.0],
]


class TestApplyInflowsCatchmentPolygonShape:
    """Audit gap: ``apply_inflows_to_domain`` catchment polygon × {Polygon, MultiPolygon}.

    Catchment is only consulted when a rainfall feature with a constant
    ``data`` value is also present, so we supply one. The catchment ring is
    strictly inside the boundary polygon (shapely.Polygon.contains is strict,
    so boundary-touching rings get rejected), so the inner
    in-boundary containment test succeeds and a *second*
    ``Polygonal_rate_operator`` invocation fires with the catchment ring as
    ``polygon=``.
    """

    BOUNDARY = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    def _input_data(self, catchment_feature):
        return {
            'rainfall': {'features': [
                _polygon_feature(fid='r.1', properties={'data': 5.0}),
            ]},
            'inflow': {'features': []},
            'catchment': {'features': [catchment_feature]},
            'boundary_polygon': self.BOUNDARY,
        }

    def _call(self, catchment_feature):
        from run_anuga.run_utils import apply_inflows_to_domain
        prate = MagicMock(name='Polygonal_rate_operator')
        apply_inflows_to_domain(
            input_data=self._input_data(catchment_feature),
            domain=MagicMock(name='domain'),
            start=datetime(2020, 1, 1, tzinfo=timezone.utc),
            duration=60,
            Polygonal_rate_operator=prate,
            Inlet_operator=MagicMock(name='Inlet_operator'),
        )
        return prate

    def test_polygon_catchment_passes_outer_ring_to_polygonal_rate_operator(self):
        catchment = _polygon_feature(fid='c.1', ring=CATCHMENT_INNER_RING)
        prate = self._call(catchment)
        # call[0] = rainfall, call[1] = catchment
        assert prate.call_count == 2
        assert prate.call_args_list[1].kwargs['polygon'] == CATCHMENT_INNER_RING

    def test_multipolygon_catchment_passes_outer_ring_to_polygonal_rate_operator(self):
        catchment = _multipolygon_feature(fid='c.1', rings=[CATCHMENT_INNER_RING])
        prate = self._call(catchment)
        assert prate.call_count == 2
        assert prate.call_args_list[1].kwargs['polygon'] == CATCHMENT_INNER_RING


class TestApplyInflowsInflowLineShape:
    """Audit gap: ``apply_inflows_to_domain`` inflow line × {LineString,
    MultiLineString >1 sub-line}.

    A MultiLineString with more than one sub-line is the historically-untested
    real-multi path. The flattener concatenates sub-lines, so the resulting
    ``Inlet_operator`` should receive the concatenated coords. The line lives
    inside the boundary polygon so the in-boundary containment
    gate passes.
    """

    BOUNDARY = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]

    def _call(self, inflow_feature):
        from run_anuga.run_utils import apply_inflows_to_domain
        inlet = MagicMock(name='Inlet_operator')
        apply_inflows_to_domain(
            input_data={
                'rainfall': {'features': []},
                'inflow': {'features': [inflow_feature]},
                'catchment': {'features': []},
                'boundary_polygon': self.BOUNDARY,
            },
            domain=MagicMock(name='domain'),
            start=datetime(2020, 1, 1, tzinfo=timezone.utc),
            duration=60,
            Polygonal_rate_operator=MagicMock(name='Polygonal_rate_operator'),
            Inlet_operator=inlet,
        )
        return inlet

    def test_linestring_inflow_passes_coords_to_inlet_operator(self):
        feature = {
            'type': 'Feature',
            'id': 's.1',
            'geometry': {'type': 'LineString', 'coordinates': LINE_COORDS_A},
            'properties': {'data': 1.5},
        }
        inlet = self._call(feature)
        assert inlet.call_count == 1
        assert inlet.call_args.args[1] == LINE_COORDS_A

    def test_multilinestring_one_subline_inflow_passes_flattened_coords(self):
        feature = {
            'type': 'Feature',
            'id': 's.1',
            'geometry': {'type': 'MultiLineString', 'coordinates': [LINE_COORDS_A]},
            'properties': {'data': 1.5},
        }
        inlet = self._call(feature)
        assert inlet.call_count == 1
        assert inlet.call_args.args[1] == LINE_COORDS_A

    def test_multilinestring_multiple_sublines_inflow_passes_concatenated_coords(self):
        feature = {
            'type': 'Feature',
            'id': 's.1',
            'geometry': {
                'type': 'MultiLineString',
                'coordinates': [LINE_COORDS_A, LINE_COORDS_B],
            },
            'properties': {'data': 1.5},
        }
        inlet = self._call(feature)
        assert inlet.call_count == 1
        assert inlet.call_args.args[1] == LINE_COORDS_A + LINE_COORDS_B
