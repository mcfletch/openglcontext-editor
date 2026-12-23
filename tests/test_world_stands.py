"""A forest grown in stands: where they are, what stands in them and what grows about them."""
import numpy as np
import pytest
from OpenGLContext.scenegraph.vegetation.cover import CoverSpecies

from OpenGLContext_editor.world.procedural import ProceduralWorld
from OpenGLContext_editor.world.species import zoned_cover
from OpenGLContext_editor.world.stands import FRINGE_SHARE, LONE_SHARE, Stands

EXTENT = 1024.0


def _points(count=40000, seed=5, spread=EXTENT / 2 - 60.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-spread, spread, count), rng.uniform(-spread, spread, count)


class TestWhereTheStandsAre:
    def test_a_stand_is_dense_at_its_heart_and_open_between(self) -> None:
        stands = Stands(EXTENT, seed=3)
        heart = stands.share(stands.centres[:, 0], stands.centres[:, 1])
        assert float(heart.min()) == 1.0
        x, z = _points()
        share = stands.share(x, z)
        assert 0.25 < float((share == 1.0).mean()) + float((share == FRINGE_SHARE).mean()) < 0.6
        assert float((share <= LONE_SHARE).mean()) > 0.4

    def test_stands_are_found_all_over_the_land(self) -> None:
        stands = Stands(EXTENT, seed=3)
        x, z = _points(2000)
        nearest = np.hypot(x[:, None] - stands.centres[:, 0], z[:, None] - stands.centres[:, 1]).min(axis=1)
        assert float(nearest.max()) < 2.0 * stands.spacing

    def test_the_same_seed_grows_the_same_stands(self) -> None:
        x, z = _points(500)
        assert np.array_equal(Stands(EXTENT, seed=3).closeness(x, z), Stands(EXTENT, seed=3).closeness(x, z))
        assert not np.array_equal(Stands(EXTENT, seed=3).closeness(x, z), Stands(EXTENT, seed=4).closeness(x, z))

    def test_rock_crops_out_in_the_open_and_never_in_a_stand(self) -> None:
        stands = Stands(EXTENT, seed=3)
        x, z = _points()
        rock = stands.outcrops(x, z)
        close = stands.closeness(x, z)
        assert float(rock[close <= 1.0].max()) == 0.0
        assert 0.05 < float((rock[close > 1.5] > 0.5).mean()) < 0.35

    def test_a_spacing_is_a_distance(self) -> None:
        with pytest.raises(ValueError):
            Stands(EXTENT, spacing=0.0)


class TestWhatGrowsAboutThem:
    def _kinds(self):
        names = ['fern_02_b', 'fern_02_c', 'shrub_04', 'nettle_plant_tall_a', 'periwinkle_plant_01',
                 'grass_medium_01_large_a', 'grass_medium_02_b', 'thistle']
        return [CoverSpecies(name=name, density=11.0) for name in names]

    def test_underbrush_then_weeds_then_grass_outward_from_the_trees(self) -> None:
        found = {one.name: one for one in zoned_cover(self._kinds())}
        under, weeds, grass = found['shrub_04'].band, found['nettle_plant_tall_a'].band, found['grass_medium_02_b'].band
        assert grass[0] == 0.0 and grass[1] < weeds[1] < under[1]
        assert grass[0] < weeds[0] < under[0]

    def test_one_plant_of_each_role_is_kept_twice_at_most_and_thinned(self) -> None:
        found = zoned_cover(self._kinds())
        assert sum(one.density for one in found if one.name != 'thistle') < 3.0
        assert 'fern_02_c' not in {one.name for one in found}

    def test_a_plant_it_does_not_know_is_left_as_it_was(self) -> None:
        found = {one.name: one for one in zoned_cover(self._kinds())}
        assert found['thistle'].density == 11.0 and found['thistle'].band is None


class TestLooseStone:
    def test_a_world_may_be_baked_without_it(self) -> None:
        world = ProceduralWorld(extent=512.0, road=False, tree_density=0.0, loose_stones=False)
        assert world.stone_layer() is None
