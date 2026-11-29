import unittest,tempfile,json,base64,copy
from pathlib import Path
from svi.protocol import digest
from svi.design import make_design,validate
from svi.engine import Experiment
from svi.random_state import capture,restore

def design():
    r=Path(__file__).resolve().parents[2]
    return make_design(json.loads((r/'03_Code/tests/fixtures/sample_20.json').read_text(encoding='utf8')))

class IntegrityTests(unittest.TestCase):
    def test_state_from_other_context_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=Experiment(tmp,design(),'general',epochs=2);e.initialize(capture())
            p=e.dest/'state.json';s=json.loads(p.read_text(encoding='utf8'));s['run_id']='wrong-context';p.write_text(json.dumps(s),encoding='utf8')
            with self.assertRaises(ValueError):e.state()
    def test_protocol_temperature_cannot_lie_about_adapter(self):
        d=design();d['protocol']['temperature']=.5;d['design_id']=digest({k:v for k,v in d.items() if k!='design_id'})
        with self.assertRaises(ValueError):validate(d)
    def test_cpu_phase_carries_cuda_rng_bytes_opaquely(self):
        import torch
        if torch.cuda.is_available():self.skipTest('This fixture targets CPU-only carry-through')
        outer=capture();s=copy.deepcopy(outer);token=base64.b64encode(b'opaque_cuda_snapshot_fixture').decode();s['torch_cuda']=[token]
        try:
            restore(s)
            self.assertEqual(capture()['torch_cuda'],[token])
        finally:restore(outer)

if __name__=='__main__':unittest.main()
