"""Import surface and logging contract of run_anuga.run_utils (TASK-5123).

run_utils is being split into a package. hydrata imports names from it (grep
`run_anuga.run_utils` over hydrata apps/ scripts/ tests/), several of them private
outline helpers, and patches others by dotted string. This test pins that surface so
the split cannot drop a name, and pins the logging contract: a record logged by any
run_utils submodule logger must reach the run log (setup_logger) and must format
through anuga_core's root formatter, which reads %(mname)s / %(lnum)s.
"""

import importlib
import importlib.util
import logging

import pytest

# Every name hydrata imports from run_anuga.run_utils (non-test code and tests) or patches
# by string 'run_anuga.run_utils.<name>'. Source: grep of the hydrata clone, TASK-5123.
HYDRATA_IMPORTED_NAMES = [
    'FEATURE_OUTSIDE_ERROR',
    'MESH_REGION_UNITS_KEY',
    'MESH_REGION_UNITS_LENGTH_M',
    'MeshRegionUnitsUnmarked',
    'OUTLINE_DUPLICATE_ERROR',
    'OUTLINE_GAP_ERROR',
    'OUTLINE_INVALID_ERROR',
    'OUTLINE_SNAP_METRES',
    '_canonical_outline_parts',
    '_chain_joins',
    '_chain_outline_parts',
    '_load_package_data',
    '_oriented_pts',
    '_outline_parts',
    'apply_inflows_to_domain',
    'assert_raster_has_no_nodata_inside_boundary',
    'check_water_features_inside_outline',
    'compute_mesh_qa',
    'compute_yieldstep',
    'create_anuga_mesh',
    'create_boundary_polygon_from_boundaries',
    'generate_stac',
    'get_utm_geo_reference',
    'make_frictions',
    'make_interior_regions',
    'setup_input_data',
]

# Names that live in the package __init__ itself.
PACKAGE_OWN_NAMES = ['RunContext', 'logger', 'settings', 'setup_logger', '_TelemetryLogHandler']

# Names run_anuga's own non-test code (cli, run, rain_check, ...) imports from run_utils.
RUN_ANUGA_IMPORTED_NAMES = [
    'apply_negative_depth_protection',
    'apply_raised_elevation_correction',
    'build_time_boundary_function',
    'extract_boundary_condition_types',
    'make_comparison_video',
    'make_interior_holes_and_tags',
    'make_raised_elevation_pairs',
    'make_video',
    'post_process_sww',
]

SUBMODULES = ['package_io', 'mesh', 'outline', 'forcing', 'postprocess', 'viz', 'legacy']


@pytest.mark.parametrize(
    'name', HYDRATA_IMPORTED_NAMES + RUN_ANUGA_IMPORTED_NAMES + PACKAGE_OWN_NAMES
)
def test_name_resolves_from_run_utils(name):
    from run_anuga import run_utils

    assert hasattr(run_utils, name), f'run_anuga.run_utils lost {name}'
    exec(f'from run_anuga.run_utils import {name}', {})


def _loggers_to_check():
    """run_utils itself plus every submodule that exists (the list grows with the split)."""
    modules = ['run_anuga.run_utils']
    if not hasattr(importlib.import_module('run_anuga.run_utils'), '__path__'):
        return modules  # still a single module, no submodules yet
    for sub in SUBMODULES:
        if importlib.util.find_spec(f'run_anuga.run_utils.{sub}') is not None:
            modules.append(f'run_anuga.run_utils.{sub}')
    return modules


def test_every_module_has_its_own_logger_with_mname_filter():
    from run_anuga._logging import MnameLnumFilter

    for module_name in _loggers_to_check():
        module = importlib.import_module(module_name)
        assert isinstance(module.logger, logging.Logger), module_name
        assert any(isinstance(f, MnameLnumFilter) for f in module.logger.filters), (
            f'{module_name}.logger lacks install_mname_filter: anuga root formatter raises KeyError mname'
        )


class _AnugaStyleRootHandler(logging.Handler):
    """Stands in for anuga_core's root handler: formats with %(mname)s / %(lnum)s."""

    def __init__(self):
        super().__init__()
        self.setFormatter(logging.Formatter('%(mname)s:%(lnum)s %(message)s'))
        self.errors = []
        self.lines = []

    def emit(self, record):
        try:
            self.lines.append(self.format(record))
        except Exception as exc:  # KeyError: 'mname' when the filter is missing
            self.errors.append(exc)


@pytest.mark.parametrize('module_name', _loggers_to_check())
def test_child_logger_record_lands_in_run_log_without_keyerror(tmp_path, module_name):
    from run_anuga import run_utils

    module = importlib.import_module(module_name)
    root = logging.getLogger()
    root_handler = _AnugaStyleRootHandler()
    root.addHandler(root_handler)
    parent = run_utils.logger
    saved_level = parent.level
    saved_handlers = parent.handlers[:]
    try:
        run_utils.setup_logger({'output_directory': str(tmp_path)}, batch_number=7)
        marker = f'surface-marker-{module_name}'
        module.logger.warning(marker)
        for h in parent.handlers:
            h.flush()
        assert marker in (tmp_path / 'run_anuga_7.log').read_text()
        assert root_handler.errors == []
        assert any(marker in line for line in root_handler.lines)
    finally:
        root.removeHandler(root_handler)
        for h in parent.handlers[:]:
            if h not in saved_handlers:
                parent.removeHandler(h)
                h.close()
        parent.setLevel(saved_level)
