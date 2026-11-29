import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from svi.design import make_design,validate
from svi.baseline import load_baseline,graph_restore
from svi.engine import Experiment
from svi.fixtures import build_fixture,FixtureAgent

def aligned():
    root=Path(__file__).resolve().parents[2]
    old=json.loads((root/'03_Code/tests/fixtures/sample_30.json').read_text(encoding='utf8'))
    return make_design(old,profile='pilot')

class AlignedDefaults(unittest.TestCase):
    def test_defaults_and_only_small_batch_override(self):
        d=aligned();validate(d);a=d['active_learning']
        self.assertEqual((d['holdout_fraction'],a['edge_multiplier'],a['pairs_per_round']),(.05,2.,20))
        self.assertEqual((a['rounds'],a['queried_training_pairs'],len(d['split']['holdout']),d['total_calls']),(14,310,21,19860))
        self.assertEqual(len(d['split']['train_pool_iteration_order'])-310,104)
    def test_same_official_split_at_same_fraction(self):
        d=aligned();b=load_baseline();g=b['PreferenceGraph'](d['options'],.05,42)
        self.assertEqual(set(g.holdout_edge_indices),set(map(tuple,d['split']['holdout'])))
    def test_image_selection_provenance_preserved(self):
        d=aligned()
        self.assertEqual(d['image_selection']['rule'],'seeded_start_then_farthest_minimum_projected_distance')
        self.assertEqual(d['image_selection']['pool_count'],474)
        self.assertEqual(d['image_selection']['seed'],1729)
    def test_initialization_never_adds_repair_edges(self):
        d=aligned();g=graph_restore(load_baseline(),d)
        self.assertEqual(json.loads(json.dumps(g.sample_regular_graph(2,None))),d['split']['initial_pairs'])
        self.assertFalse(d['method']['connectivity_repair'])
    def test_saved_None_seed_selection_is_replayed_after_commit_interruption(self):
        d=aligned();agent=FixtureAgent(build_fixture(d))
        with tempfile.TemporaryDirectory() as t:
            e=Experiment(Path(t),d,'general',epochs=1);e.initialize()
            self.assertTrue(e.collect(agent,1000)['complete']);e.fit()
            with patch.object(e,'commit',side_effect=InterruptedError('commit interruption')):
                with self.assertRaises(InterruptedError):e.select_next()
            saved=json.loads((e.dest/'history/round_01_selection.json').read_text(encoding='utf8'))
            with patch.dict(e.b,{'generate_additional_pairs':lambda *a,**k:(_ for _ in ()).throw(AssertionError('must replay saved pairs'))}):
                result=e.select_next()
            self.assertEqual(json.loads(json.dumps(result['pairs'])),saved['pairs'])
            self.assertEqual(result['rng'],saved['rng_after'])

if __name__=='__main__':unittest.main()
