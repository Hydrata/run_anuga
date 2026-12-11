import argparse
import json
import logging
import os
from pathlib import Path

from run_anuga._logging import install_mname_filter
from run_anuga.config import ScenarioConfig, check_required_capabilities
from run_anuga.culverts import (
    CULVERT_CAPABILITY,
    CulvertBuildError,
    check_culvert_placement,
    load_culverts,
)
from run_anuga.run_utils.outline import create_boundary_polygon_from_boundaries

logger = logging.getLogger(__name__)
install_mname_filter(logger)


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
