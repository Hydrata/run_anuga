"""TASK-4827: drawn friction polygons survive when a friction raster is attached.

ANUGA's composite_quantity_setting_function is FIRST-match, so priority order
is: Mannings buildings, drawn friction polygons, then the raster Extent.
"""

from run_anuga import defaults
from run_anuga.run_utils import make_frictions

RING = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]]
RING_B = [[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 20.0]]


def _poly(ring):
    return {'type': 'Polygon', 'coordinates': [ring]}


def test_drawn_polygons_precede_raster_extent():
    input_data = {
        'friction_raster_filename': '/tmp/x.tif',
        'friction': {'features': [{'geometry': _poly(RING), 'properties': {'mannings': 0.03}}]},
    }
    result = make_frictions(input_data)
    assert result == [(RING, 0.03), ['Extent', '/tmp/x.tif']]


def test_buildings_then_drawn_then_raster_and_no_all_fallback():
    input_data = {
        'friction_raster_filename': '/tmp/x.tif',
        'building': {'features': [{'geometry': _poly(RING_B), 'properties': {'method': 'Mannings'}}]},
        'friction': {'features': [{'geometry': _poly(RING), 'properties': {'mannings': 0.05}}]},
    }
    result = make_frictions(input_data)
    assert result == [(RING_B, defaults.BUILDING_MANNINGS_N), (RING, 0.05), ['Extent', '/tmp/x.tif']]
    assert not any(pair[0] == 'All' for pair in result)


def test_raster_only_unchanged():
    assert make_frictions({'friction_raster_filename': '/tmp/x.tif'}) == [['Extent', '/tmp/x.tif']]
