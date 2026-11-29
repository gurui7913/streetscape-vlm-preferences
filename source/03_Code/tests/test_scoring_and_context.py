import unittest,json,tempfile
from pathlib import Path
from svi.analysis import score,evaluate_mode
from svi.baseline import load_baseline
from svi.session import ContextSession,technical_smoke
from svi.design import make_design

class ScoringAndContextTests(unittest.TestCase):
    def test_baseline_prediction_and_label_ties_score_as_positive(self):
        import numpy as np
        b=load_baseline();g=b['PreferenceGraph']([dict(id=i,description=str(i)) for i in range(2)],0,42)
        pref=[dict(option_A=g.options_by_id[0],option_B=g.options_by_id[1],probability_A=.5,aux_data={})]
        u={i:dict(mean=np.float32(0),variance=np.float32(1)) for i in range(2)}
        r=score(b,g,u,pref,[(0,1)])
        self.assertEqual(r['baseline_metrics']['accuracy'],1)
        self.assertTrue(r['pairs'][0]['direction_correct'])
        self.assertIsNone(r['pairs'][0]['diagnostic_direction_excluding_ties'])
    def test_context_handles_are_named_and_expected_round_is_checked(self):
        root=Path(__file__).resolve().parents[2];d=make_design(json.loads((root/'03_Code/tests/fixtures/sample_20.json').read_text(encoding='utf8')))
        class Agent:
            def __call__(self,req):return {'raw':'A'}
        with tempfile.TemporaryDirectory() as tmp:
            session=ContextSession(tmp,d,'general',Agent(),'synthetic',epochs=2)
            with self.assertRaises(AttributeError):session.context='leisure'
            session.initialize()
            with self.assertRaises(ValueError):session.collect(round_index=1,max_calls=1)
            with self.assertRaises(ValueError):session.start_test()
            with self.assertRaises(ValueError):technical_smoke(tmp,d,Agent(),'general',5)
    def test_same_context_guard_not_removed_for_transfer(self):
        with self.assertRaises(ValueError):evaluate_mode('unused',{},'synthetic','general','leisure',mode='within_context')
    def test_pair_loss_uses_same_float_precision_as_baseline_vector_loss(self):
        import numpy as np
        b=load_baseline();g=b['PreferenceGraph']([dict(id=i,description=str(i)) for i in range(2)],0,42)
        pref=[dict(option_A=g.options_by_id[0],option_B=g.options_by_id[1],probability_A=.73,aux_data={})]
        u={0:dict(mean=np.float32(.3),variance=np.float32(.7)),1:dict(mean=np.float32(-.1),variance=np.float32(1.2))}
        r=score(b,g,u,pref,[(0,1)])
        self.assertAlmostEqual(r['pairs'][0]['log_loss'],r['baseline_metrics']['log_loss'],places=12)

if __name__=='__main__':unittest.main()
