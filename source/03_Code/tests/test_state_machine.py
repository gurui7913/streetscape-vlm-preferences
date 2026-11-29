import unittest,tempfile,json,copy
from pathlib import Path
from svi.design import make_design
from svi.random_state import capture
try:
    from svi.engine import Experiment
except ImportError:Experiment=None

def fixture_design():
    root=Path(__file__).resolve().parents[2]
    return make_design(json.loads((root/'03_Code/tests/fixtures/sample_20.json').read_text(encoding='utf8')))

class StateTests(unittest.TestCase):
    def test_partial_calls_refuse_fit_and_resume(self):
        self.assertIsNotNone(Experiment,'experiment state machine missing')
        with tempfile.TemporaryDirectory() as tmp:
            e=Experiment(tmp,fixture_design(),'general',epochs=2)
            e.initialize(capture())
            r=e.collect(lambda req:{'raw':'A'},max_calls=3)
            self.assertEqual(r['new_calls'],3)
            with self.assertRaises(ValueError):e.fit()
            e2=Experiment(tmp,fixture_design(),'general',epochs=2)
            self.assertEqual(e2.collect(lambda req:{'raw':'A'},max_calls=2)['stored_calls'],5)
    def test_transport_exception_is_not_half_vote_or_completed_slot(self):
        self.assertIsNotNone(Experiment,'experiment state machine missing')
        with tempfile.TemporaryDirectory() as tmp:
            e=Experiment(tmp,fixture_design(),'general',epochs=2);e.initialize(capture())
            def fail(req):raise RuntimeError('synthetic transport/OOM')
            r=e.collect(fail,max_calls=1)
            self.assertEqual(r['stored_calls'],0);self.assertEqual(r['new_calls'],0)
            self.assertFalse(r['complete'])
    def test_initial_disconnected_graph_is_diagnostic_not_fit_gate(self):
        self.assertIsNotNone(Experiment,'experiment state machine missing')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(__file__).resolve().parents[2]
            d=make_design(json.loads((root/'03_Code/tests/fixtures/sample_30.json').read_text(encoding='utf8')))
            self.assertGreater(len(d['split']['initial_component_sizes']),1)
            e=Experiment(tmp,d,'general',epochs=2);e.initialize(capture())
            while not e.collect(lambda req:{'raw':'A'},max_calls=200)['complete']:pass
            f=e.fit();self.assertEqual(f['fits_this_stage'],1)
            self.assertIn('components',f['diagnostics'])

if __name__=='__main__':unittest.main()
