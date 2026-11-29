"""Current selected-pair protocol: fixed synthetic answers, no real VLM calls."""
import asyncio,contextlib,copy,io,json,random,sys,time
from pathlib import Path
from unittest.mock import patch
from svi.baseline import load_baseline,graph_restore,graph_dump,pack_utilities,unpack_utilities
from svi.engine import Experiment,freeze_all
from svi.fixtures import FixtureAgent,build_fixture
from svi.random_state import capture,restore
from svi.protocol import digest,write_json
from svi.reference_audit import differences,observed_log

def reference(d,fixture,launch,epochs):
    b=load_baseline();restore(launch);g=graph_restore(b,d);log=[];selected=[];pseudo=[]
    fit=b['fit_thurstonian_model'];choose=b['generate_additional_pairs'];labels=b['generate_pseudolabels']
    def fitting(graph,num_epochs=1000,learning_rate=.01):
        before=capture();u,loss,acc=fit(graph,num_epochs,learning_rate)
        log.append(dict(graph=graph_dump(graph),utilities=pack_utilities(u),loss=float(loss),accuracy=float(acc),
                        rng_before=digest(before),rng_after=digest(capture())))
        return u,loss,acc
    def selecting(*a,**k):
        result=choose(*a,**k);selected.append(copy.deepcopy(result));return result
    def labeling(*a,**k):
        result=labels(*a,**k);pseudo.extend([(a,z,counts[a],counts[z]) for (a,z),counts in result.items()]);return result
    async def responses(agent,prompts,system_message=None,K=10,**kwargs):
        out={}
        for i,prompt in enumerate(prompts):
            x,y=map(int,prompt.split('|'));a,z=sorted((x,y));order='AB' if x==a else 'BA'
            out[i]=[fixture['answers'][f'{a},{z},{order},{k}']['raw'] for k in range(K)]
        return out
    b.update(fit_thurstonian_model=fitting,generate_additional_pairs=selecting,generate_pseudolabels=labeling,generate_responses=responses)
    p=d['active_learning']
    model=b['ThurstonianActiveLearningUtilityModel'](unparseable_mode='distribution',comparison_prompt_template='{option_A}|{option_B}',
        system_message='You are a helpful assistant.',with_reasoning=False,num_epochs=epochs,learning_rate=.01,
        edge_multiplier=p['edge_multiplier'],degree=p['degree'],num_edges_per_iteration=p['pairs_per_round'],P=p['P'],Q=p['Q'],
        use_pseudolabels=True,pseudolabel_confidence_threshold=.95,seed=p['seed'],K=d['K'])
    asyncio.run(model.fit(g,None));return dict(fits=log,selections=selected,pseudo=pseudo)

def main():
    root=Path(__file__).resolve().parents[2]
    d=json.loads((root/'01_Data/pilot/candidate_design.json').read_text(encoding='utf8'))
    out=root/'08_Validation/current';out.mkdir(parents=True,exist_ok=True)
    run=out/'synthetic_pipeline'
    if run.exists():raise ValueError('Validation already exists; preserve it instead of overwriting')
    epochs=200;report={'synthetic_only':True,'real_model_calls':0,'epochs_for_validation':epochs,'research_epochs':1000,
        'research_call_budget':d['total_calls'],'seed_None_entropy_controlled_only_in_test':True,
        'note':'None-seeded Python/NumPy entropy is fixed only for this CPU trajectory comparison. Production default None is unchanged.'}
    log=io.StringIO();original_seed=random.seed
    import numpy as np,torch
    np_seed=np.random.seed
    def py_seed(value=None,*args,**kwargs):return original_seed(8128 if value is None else value,*args,**kwargs)
    def numpy_seed(value=None):return np_seed(8128 if value is None else value)
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026);launch=capture()
    start=time.time()
    try:
        with contextlib.redirect_stdout(log),patch('random.seed',py_seed),patch('numpy.random.seed',numpy_seed):
            fixture=build_fixture(d)
            ref=reference(d,fixture,launch,epochs)
            experiments={};counts={};pseudos={}
            for context in d['contexts']:
                e=Experiment(run,d,context,epochs=epochs);e.initialize(launch)
                f=fixture if context=='general' else build_fixture(d,context,purpose_change=True)
                agent=FixtureAgent(f)
                for index in range(d['active_learning']['rounds']+1):
                    if index:e.select_next()
                    while not e.collect(agent,1000)['complete']:pass
                    e.fit()
                final=e.finalize();experiments[context]=(e,agent);pseudos[context]=final['pseudo_count']
                counts[context]=sum(len(list((e.dest/f'round_{i:02}/responses.jsonl').read_text(encoding='utf8').splitlines())) for i in range(d['active_learning']['rounds']+1))
            gen=experiments['general'][0]
            report['reference_vs_current_stages']=differences(ref['fits'],observed_log(gen))
            for i,pairs in enumerate(ref['selections'],1):
                actual=json.loads((gen.dest/f'history/round_{i:02}_selection.json').read_text(encoding='utf8'))['pairs']
                assert json.loads(json.dumps(pairs))==actual
            actual_pseudo=json.loads((gen.dest/'history/final_fit.json').read_text(encoding='utf8'))['pseudolabels']
            assert ref['pseudo']==[(r['option_A']['id'],r['option_B']['id'],r['aux_data']['count_A'],r['aux_data']['count_B']) for r in actual_pseudo]
            freeze_all(run,d,'synthetic')
            for context,(e,agent) in experiments.items():
                e.select_holdout()
                while not e.collect(agent,1000)['complete']:pass
                counts[context]+=len((e.dest/'holdout/responses.jsonl').read_text(encoding='utf8').splitlines())
            from svi.analysis import analyze
            result=analyze(run,d,'synthetic',bootstrap=100)
            report.update(stored_synthetic_answers=counts,total_synthetic_answers=sum(counts.values()),pseudo_counts=pseudos,
                official_selection_order_exact=True,official_pseudolabels_exact=True,
                all_five_prediction_modes_evaluated=True,source_parameters_frozen=True,
                initial_components=d['split']['initial_component_sizes'],passed=True,elapsed_seconds=time.time()-start)
            assert sum(counts.values())==d['total_calls']
    except Exception:
        import traceback
        report.update(passed=False,error=traceback.format_exc());log.write(report['error'])
    (out/'pipeline.log').write_text(log.getvalue(),encoding='utf8');write_json(out/'CURRENT_VALIDATION_REPORT.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
