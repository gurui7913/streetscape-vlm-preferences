import unittest, tempfile, copy
from pathlib import Path
try:
    from svi.baseline import load_baseline, aggregate_primary
    from svi.random_state import capture, restore
    from svi.design import make_design, validate
except ImportError:
    load_baseline=aggregate_primary=capture=restore=make_design=validate=None

class BaselineContract(unittest.TestCase):
    def test_original_definitions_available(self):
        self.assertIsNotNone(load_baseline,'locked definitions not loaded')
        b=load_baseline()
        self.assertIn('sample_regular_graph',b['PreferenceGraph'].__dict__)
        self.assertIn('ThurstonianActiveLearningUtilityModel',b)
    def test_primary_is_distribution_pooled_and_strict_is_diagnostic(self):
        self.assertIsNotNone(aggregate_primary,'baseline aggregation missing')
        b=load_baseline();g=b['PreferenceGraph']([dict(id=i,description=str(i)) for i in range(4)],0,42)
        rows=[dict(a=0,b=1,order='AB',rep=0,raw='Answer: A'),dict(a=0,b=1,order='AB',rep=1,raw='?'),
              dict(a=0,b=1,order='BA',rep=0,raw='B'),dict(a=0,b=1,order='BA',rep=1,raw='A or B')]
        primary,diagnostic=aggregate_primary(b,g,[(0,1)],rows,2)
        self.assertEqual(primary[0]['aux_data']['total_responses'],4)
        # Locked Qwen last-token extractor maps A or B to B (underlying original A).
        self.assertEqual(primary[0]['probability_A'],.875)
        self.assertEqual(diagnostic[0]['AB']['valid'],0)
    def test_rng_state_roundtrip_does_not_reseed_each_fit(self):
        self.assertIsNotNone(capture,'RNG checkpoint missing')
        import random,numpy as np,torch
        initial=capture();sample=(random.random(),np.random.rand(),torch.rand(3).tolist())
        restore(initial)
        self.assertEqual(sample,(random.random(),np.random.rand(),torch.rand(3).tolist()))
    def test_historical_design_original_order_and_formula(self):
        self.assertIsNotNone(make_design,'restored design missing')
        root=Path(__file__).resolve().parents[2]
        import json
        old=json.loads((root/'03_Code/tests/fixtures/sample_30.json').read_text(encoding='utf8'))
        d=make_design(old)
        validate(d)
        self.assertEqual(d['active_learning']['rounds'],3)
        self.assertEqual(d['fitting']['fits_per_stage'],1)
        self.assertEqual(d['active_learning']['seed_policy'],'same_self_seed_every_round')
        self.assertEqual(d['method']['unparseable_mode'],'distribution')
        self.assertEqual(d['method']['main_aggregation'],'original_process_responses')

if __name__=='__main__':unittest.main()
