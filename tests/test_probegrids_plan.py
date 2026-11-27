"""Planning a probe-grid bake: which grids, how many probes, what they are called, what records them (no GL)."""
import json
import math

import numpy as np
import pytest
from OpenGLContext.loaders import probegridfile

from OpenGLContext_editor.bake import lighting, probegrids
from OpenGLContext_editor.bake.bounds import BoundingBox
from tests.lighting_world import bake_room


@pytest.fixture
def room_targets(tmp_path):
    bake_room(str(tmp_path))
    return lighting.find_targets(str(tmp_path))


def _plans(targets, **named):
    return probegrids.plan_probe_grids(targets, **named)


def test_a_grid_is_the_size_of_its_tile_with_a_probe_every_spacing(room_targets):
    plan, = _plans(room_targets, spacing=2.0)
    assert np.allclose(plan.size, (8.0, 3.4, 8.0), atol=1e-3)
    assert np.allclose(plan.center, (0.0, 1.5, 0.0), atol=1e-3)
    assert plan.counts == (5, 3, 5)
    assert plan.probes == 75
    assert np.allclose(plan.spacing, (2.0, 1.7, 2.0), atol=1e-3)


def test_a_margin_grows_the_grid_on_every_side(room_targets):
    plan, = _plans(room_targets, spacing=2.0, margin=1.0)
    assert np.allclose(plan.size, (10.0, 5.4, 10.0), atol=1e-3)


def test_a_grid_is_held_to_the_most_probes_asked_for_by_widening_its_spacing(room_targets):
    plan, = _plans(room_targets, spacing=0.5, max_probes=100)
    assert 1 < plan.probes <= 100
    assert max(plan.spacing) > 0.5


def test_a_flat_tile_has_one_layer_of_probes():
    flat = lighting.Targets('/world', None, [lighting.Target('t.glb', BoundingBox((0, 0, 0), (8, 0, 8)))])
    plan, = _plans(flat, spacing=4.0)
    assert plan.counts == (3, 1, 3)


def test_a_tile_smaller_than_the_spacing_gets_a_probe_at_each_end_at_most():
    small = lighting.Targets('/world', None, [lighting.Target('t.glb', BoundingBox((0, 0, 0), (1, 1, 1)))])
    plan, = _plans(small, spacing=4.0)
    assert plan.counts == (1, 1, 1)


def test_the_files_are_named_for_the_document_and_kept_beside_it(room_targets):
    plan, = _plans(room_targets)
    assert plan.irradiance == 'probegrids/t_0_0_0.irradiance.ogpg'
    assert plan.visibility == 'probegrids/t_0_0_0.visibility.ogpg'


def test_a_document_in_a_directory_keeps_its_files_in_that_directory():
    found = lighting.Targets('/world', None, [lighting.Target('inner/t_0.glb', BoundingBox((0, 0, 0), (4, 4, 4)))])
    plan, = _plans(found)
    assert plan.irradiance == 'inner/probegrids/t_0.irradiance.ogpg'
    assert plan.hook()['irradiance'] == 'probegrids/t_0.irradiance.ogpg'


def test_without_visibility_no_visibility_file_is_planned(room_targets):
    plan, = _plans(room_targets, visibility=False)
    assert plan.visibility is None and 'visibility' not in plan.hook()


def test_the_hook_is_the_block_the_engine_loads_a_grid_from(room_targets):
    plan, = _plans(room_targets, spacing=2.0, bias=0.3, intensity=1.5)
    assert plan.hook() == {
        'kind': 'probegrid', 'size': [pytest.approx(8.0, abs=1e-3), pytest.approx(3.4, abs=1e-3),
                                      pytest.approx(8.0, abs=1e-3)],
        'resolution': [5, 3, 5], 'bias': 0.3, 'intensity': 1.5,
        'irradiance': 'probegrids/t_0_0_0.irradiance.ogpg',
        'visibility': 'probegrids/t_0_0_0.visibility.ogpg'}


@pytest.mark.parametrize('named', [dict(spacing=0.0), dict(spacing=-1.0), dict(spacing=math.nan),
                                   dict(max_probes=0), dict(margin=-1.0),
                                   dict(max_probes=probegridfile.MAXIMUM_PROBES + 1)])
def test_a_request_the_engine_could_not_hold_is_refused(room_targets, named):
    with pytest.raises(ValueError):
        _plans(room_targets, **named)


def _document():
    return {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'name': 'part'}]}


def test_a_node_carrying_the_hook_is_added_to_the_scene_at_the_grids_centre(room_targets):
    plan, = _plans(room_targets, spacing=2.0)
    document = _document()
    probegrids.place_grid(document, plan)
    node = document['nodes'][1]
    assert node['name'] == probegrids.NODE_NAME
    assert node['translation'] == pytest.approx(list(plan.center))
    assert node['extensions']['OGLC_hook'] == plan.hook()
    assert document['scenes'][0]['nodes'] == [0, 1]
    assert 'OGLC_hook' in document['extensionsUsed']


def test_placing_a_grid_again_changes_the_node_it_made(room_targets):
    plan, = _plans(room_targets, spacing=2.0)
    document = _document()
    probegrids.place_grid(document, plan)
    probegrids.place_grid(document, _plans(room_targets, spacing=4.0)[0])
    assert len(document['nodes']) == 2
    assert document['nodes'][1]['extensions']['OGLC_hook']['resolution'] == [3, 2, 3]
    assert document['extensionsUsed'].count('OGLC_hook') == 1


def test_a_document_with_no_scene_gets_one_holding_the_grid(room_targets):
    plan, = _plans(room_targets)
    document = {'asset': {'version': '2.0'}}
    probegrids.place_grid(document, plan)
    assert document['scenes'] == [{'nodes': [0]}] and document['scene'] == 0


def test_clearing_a_grids_data_keeps_its_node_and_leaves_it_empty(room_targets):
    plan, = _plans(room_targets)
    document = _document()
    probegrids.place_grid(document, plan)
    assert probegrids.clear_grid_data(document)
    hook = document['nodes'][1]['extensions']['OGLC_hook']
    assert 'irradiance' not in hook and 'visibility' not in hook and hook['kind'] == 'probegrid'
    assert not probegrids.clear_grid_data(_document())


def test_the_tileset_records_each_grid_and_a_second_record_replaces_the_first(room_targets):
    plans = _plans(room_targets, spacing=2.0)
    path = room_targets.tileset
    probegrids.record_grids(path, plans)
    probegrids.record_grids(path, plans)
    with open(path) as handle:
        recorded = json.load(handle)['extras']['lighting']['probeGrids']
    assert recorded == [{'content': 't_0_0_0.glb', 'center': pytest.approx(list(plans[0].center)),
                         'size': pytest.approx(list(plans[0].size)), 'resolution': [5, 3, 5],
                         'irradiance': 'probegrids/t_0_0_0.irradiance.ogpg',
                         'visibility': 'probegrids/t_0_0_0.visibility.ogpg'}]
