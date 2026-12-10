"""TASK-4844 (epic 4814 W4.4): run_anuga takes the land-use Manning's-n raster like any friction raster and needs no code change.

The raster Hydrata makes from the accepted land-use class n (``gn_anuga.landuse_friction``) is a plain float GeoTIFF of n at the
terrain's cell size. ``make_frictions`` keeps the building patches (method Mannings) and the drawn friction polygons AHEAD of the
raster's ``['Extent', file]`` and ANUGA takes the first match, so a drawn polygon is the polygon override for n and a building keeps
its own n. Before a raster is attached the model has the buildings, the drawn polygons and ``DEFAULT_MANNINGS_N`` (L9).
"""
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from run_anuga import defaults
from run_anuga.run_utils import make_frictions

SQUARE = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]      # noqa: E731


def _feature(coords, **properties):
    return {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [coords]}, 'properties': properties}


def _landuse_raster(path):
    """A land-use n raster of 1 m cells covering the 100 m x 100 m domain with a metre to spare (ANUGA refuses a point on the raster's
    own edge): the west half 0.035 (grassland), the east half 0.10 (built-up, lumped)."""
    grid = np.full((102, 102), 0.035, dtype=np.float32)
    grid[:, 51:] = 0.10
    with rasterio.open(path, 'w', driver='GTiff', height=102, width=102, count=1, dtype='float32', crs='EPSG:32756',
                       transform=Affine(1.0, 0, -1.0, 0, -1.0, 101.0), nodata=-9999.0) as dst:
        dst.write(grid, 1)
    return str(path)


def test_the_default_n_is_the_one_constant_land_use_falls_back_to():
    assert defaults.DEFAULT_MANNINGS_N == 0.04
    assert make_frictions({}) == [['All', defaults.DEFAULT_MANNINGS_N]]                 # L9: nothing attached, 0.04 everywhere


def test_buildings_and_drawn_polygons_stay_ahead_of_the_land_use_raster(tmp_path):
    raster = _landuse_raster(tmp_path / 'landuse_friction.tif')
    frictions = make_frictions({
        'building': {'features': [_feature(SQUARE(10, 10, 14, 14), method='Mannings'), _feature(SQUARE(60, 60, 64, 64), method='Raised')]},
        'friction': {'features': [_feature(SQUARE(70, 10, 90, 30), mannings=0.08)]},
        'friction_raster_filename': raster,
    })
    assert [f[1] for f in frictions[:2]] == [defaults.BUILDING_MANNINGS_N, 0.08]        # building patch, then the drawn polygon
    assert frictions[-1] == ['Extent', raster] and not any(f[0] == 'All' for f in frictions)       # no 'All' with a raster
    assert len(frictions) == 3                                                          # a Raised building adds no friction patch


@pytest.mark.requires_anuga
def test_the_composite_friction_takes_the_building_then_the_drawn_polygon_then_the_land_use_n(tmp_path):
    import anuga
    from anuga.utilities import quantity_setting_functions as qs
    raster = _landuse_raster(tmp_path / 'landuse_friction.tif')
    frictions = make_frictions({
        'building': {'features': [_feature(SQUARE(10, 10, 20, 20), method='Mannings')]},
        'friction': {'features': [_feature(SQUARE(60, 10, 90, 40), mannings=0.08)]},
        'friction_raster_filename': raster,
    })
    domain = anuga.rectangular_cross_domain(20, 20, len1=100.0, len2=100.0)
    domain.set_quantity('friction', qs.composite_quantity_setting_function(frictions, domain, verbose=False), verbose=False)
    x, y = domain.get_centroid_coordinates(absolute=True).T
    n = domain.quantities['friction'].centroid_values

    def at(px, py):
        return float(n[np.argmin((x - px) ** 2 + (y - py) ** 2)])
    assert at(15, 15) == pytest.approx(defaults.BUILDING_MANNINGS_N)                    # inside the building: its own n
    assert at(75, 25) == pytest.approx(0.08)                                            # inside the drawn polygon (on the 0.10 half)
    assert at(25, 75) == pytest.approx(0.035, abs=1e-6)                                 # elsewhere west: the land-use n
    assert at(95, 95) == pytest.approx(0.10, abs=1e-6)                                  # elsewhere east: the land-use n
