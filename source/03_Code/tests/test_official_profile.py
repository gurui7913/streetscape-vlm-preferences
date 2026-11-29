import copy,json,tempfile,unittest
from pathlib import Path
from svi.design import make_design,validate
from svi.baseline import load_baseline,graph_restore,aggregate_primary,request_schedule
from svi.engine import Experiment
from svi.fixtures import build_fixture,FixtureAgent

def design():
    root=Path(__file__).resolve().parents[2]
    old=json.loads((root/'03_Code/tests/fixtures/sample_30.json').read_text(encoding='utf8'))
    return make_design(old,profile='historical_selected_pairs')

class OfficialProfile(unittest.TestCase):
    def test_selected_pair_budget_keeps_pseudo_candidates(self):
        d=design();validate(d)
        self.assertEqual((d['total_calls'],len(d['split']['holdout']),d['active_learning']['rounds']),(9000,60,3))
        self.assertEqual(d['active_learning']['queried_training_pairs'],90)
        self.assertEqual(len(d['split']['train_pool_iteration_order'])-90,285)
        self.assertEqual(d['active_learning']['pairs_per_round'],20)
        self.assertIsNone(d['active_learning']['seed'])
    def test_official_messages_times_K_enumeration(self):
        rows=request_schedule([(10,20),(30,40)],2,'general')
        self.assertEqual([(r['a'],r['order'],r['rep']) for r in rows],
                         [(10,'AB',0),(10,'BA',0),(30,'AB',0),(30,'BA',0),(10,'AB',1),(10,'BA',1),(30,'AB',1),(30,'BA',1)])
    def test_raw_ambiguous_answer_is_not_preselected(self):
        d=design();b=load_baseline();g=graph_restore(b,d);pairs=[tuple(d['split']['initial_pairs'][0])]
        rows=[dict(a=a,b=z,order=order,rep=k,raw='A or B',response='B') for a,z in pairs for order in ('AB','BA') for k in range(10)]
        pref,_=aggregate_primary(b,g,pairs,rows,10,response_parser='official_raw')
        self.assertEqual(pref[0]['probability_A'],.5)
        self.assertEqual(pref[0]['aux_data']['count_A'],10)
        self.assertEqual(pref[0]['aux_data']['count_B'],10)
    def test_initial_graph_is_original_and_never_repaired(self):
        d=design();b=load_baseline();g=graph_restore(b,d)
        actual=g.sample_regular_graph(2,None)
        self.assertEqual(json.loads(json.dumps(actual)),d['split']['initial_pairs'])
        self.assertEqual(d['method']['connectivity_repair'],False)
    def test_resume_keeps_official_request_order(self):
        d=design();fixture=build_fixture(d);agent=FixtureAgent(fixture)
        with tempfile.TemporaryDirectory() as t:
            e=Experiment(Path(t),d,'general',epochs=3);s=e.initialize()
            expected=request_schedule(s['pairs'],10,'general')
            with self.assertRaises(InterruptedError):e.collect(agent,8,interrupt_after=3)
            e.collect(agent,5)
            rows,_=e.read_rows(e.state())
            self.assertEqual([(r['a'],r['b'],r['order'],r['rep']) for r in rows],
                             [(r['a'],r['b'],r['order'],r['rep']) for r in expected[:8]])

if __name__=='__main__':unittest.main()
