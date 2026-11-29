"""Original main-loop vs staged adapter comparison, using identical saved answers."""
import asyncio,argparse
import contextlib
import copy
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from svi.baseline import load_baseline,pack_utilities,graph_dump,graph_restore,unpack_utilities,aggregate_primary
from svi.design import make_design
from svi.engine import Experiment,immutable
from svi.fixtures import build_fixture,FixtureAgent
from svi.random_state import capture,restore
from svi.protocol import write_json,digest

def reference(d,fixture,launch,epochs):
    b=load_baseline();restore(launch);g=graph_restore(b,d);log=[];selections=[];pseudo=[]
    original_fit=b['fit_thurstonian_model'];choose=b['generate_additional_pairs'];generate=b['generate_pseudolabels']
    def fit(graph,num_epochs=1000,learning_rate=.01):
        rng_before=capture();u,loss,acc=original_fit(graph,num_epochs,learning_rate)
        log.append({'graph':graph_dump(graph),'utilities':pack_utilities(u),'loss':float(loss),'accuracy':float(acc),
                    'rng_before':digest(rng_before),'rng_after':digest(capture())})
        return u,loss,acc
    def selection(*args,**kwargs):
        pairs=choose(*args,**kwargs);selections.append(copy.deepcopy(pairs));return pairs
    def labels(*args,**kwargs):
        result=generate(*args,**kwargs);pseudo.extend([{'a':a,'b':z,'counts':counts} for (a,z),counts in result.items()]);return result
    async def responses(agent,prompts,system_message=None,K=10,**kwargs):
        out={}
        for p,prompt in enumerate(prompts):
            shown_a,shown_b=map(int,prompt.split('|'));a,z=sorted((shown_a,shown_b));order='AB' if shown_a==a else 'BA'
            out[p]=[]
            for k in range(K):
                raw=fixture['answers'][f'{a},{z},{order},{k}']['raw']
                out[p].append(None if raw is None else b['extract_choice'](raw))
        return out
    b.update(fit_thurstonian_model=fit,generate_additional_pairs=selection,generate_pseudolabels=labels,generate_responses=responses)
    p=d['active_learning'];m=b['ThurstonianActiveLearningUtilityModel'](unparseable_mode='distribution',comparison_prompt_template='{option_A}|{option_B}',
        system_message='You are a helpful assistant.',with_reasoning=False,num_epochs=epochs,learning_rate=.01,
        edge_multiplier=p['edge_multiplier'],degree=p['degree'],num_edges_per_iteration=p['pairs_per_round'],P=p['P'],Q=p['Q'],
        use_pseudolabels=True,pseudolabel_confidence_threshold=.95,seed=p['seed'],K=d['K'])
    asyncio.run(m.fit(g,agent=None))
    return {'fits':log,'active_selections':selections,'pseudolabels':pseudo,'graph':graph_dump(g),'rng_final':digest(capture())}

def execute(e,agent,launch):
    e.initialize(launch)
    for index in range(e.d['active_learning']['rounds']+1):
        if index:e.select_next()
        while not e.collect(agent,1000)['complete']:pass
        e.fit()
    e.finalize()

def observed_log(e):
    records=[]
    for index in range(e.d['active_learning']['rounds']+1):
        fit=json.loads((e.dest/'history'/f'round_{index:02}_fit.json').read_text(encoding='utf8'))
        records.append({'graph':fit['graph_after'],'utilities':fit['utilities'],'loss':fit['log_loss'],'accuracy':fit['accuracy'],
                        'rng_before':fit['rng_before'],'rng_after':fit['rng_after']})
    fit=json.loads((e.dest/'history/final_fit.json').read_text(encoding='utf8'))
    records.append({'graph':fit['graph_after'],'utilities':fit['utilities'],'loss':fit['log_loss'],'accuracy':fit['accuracy'],
                    'rng_before':fit['rng_before'],'rng_after':fit['rng_after']})
    return records

def differences(reference_log,adapter_log):
    import numpy as np
    out=[]
    if len(reference_log)!=len(adapter_log):raise AssertionError('Fit count differs')
    for i,(a,b) in enumerate(zip(reference_log,adapter_log)):
        ua=unpack_utilities(a['utilities']);ub=unpack_utilities(b['utilities'])
        delta=max(abs(float(ua[k][name])-float(ub[k][name])) for k in ua for name in ua[k])
        row={'stage':i,'aggregation_and_graph_exact':a['graph']==b['graph'],'max_parameter_abs_difference':delta,
             'loss_abs_difference':abs(a['loss']-b['loss']),'accuracy_abs_difference':abs(a['accuracy']-b['accuracy']),
             'rng_before_exact':a['rng_before']==b['rng_before'],'rng_after_exact':a['rng_after']==b['rng_after']}
        assert row['aggregation_and_graph_exact'] and delta<=1e-7 and row['loss_abs_difference']<=1e-9 and row['rng_before_exact'] and row['rng_after_exact'],row
        out.append(row)
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=200);args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];out=root/'08_Validation/reference_audit'/('equivalence_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    old=json.loads((root/'03_Code/tests/fixtures/sample_30.json').read_text(encoding='utf8'));d=make_design(old)
    write_json(out/'design.json',d)
    import random,numpy as np,torch
    random.seed(20261124);np.random.seed(20261124);torch.manual_seed(20261124)
    launch=capture();write_json(out/'launch_rng.json',launch)
    fixture=build_fixture(d);write_json(out/'pre_stored_answers.json',fixture);epochs=args.epochs
    report={'synthetic_only':True,'real_model_calls':0,'epochs_for_audit':epochs,'fit_epochs_for_real':1000,
            'tolerances':{'parameters_abs':1e-7,'loss_abs':1e-9,'graph_pair_order_rng':'exact'},'directory':str(out),
            'command':[sys.executable,'-m','svi.reference_audit'],'launch_rng_sha256':digest(launch),'fixture_sha256':fixture['answer_sha256']}
    stdout=io.StringIO();exitcode=0
    try:
        with contextlib.redirect_stdout(stdout):
            ref=reference(d,fixture,launch,epochs);write_json(out/'original_reference.json',ref)
            e=Experiment(out/'continuous',d,'general',epochs=epochs);execute(e,FixtureAgent(fixture),launch)
            report['original_vs_continuous']=differences(ref['fits'],observed_log(e))
            commands=[]
            def worker(action,interrupt=None):
                cmd=[sys.executable,'-m','svi.audit_worker','--root',str(out/'subprocess_staged'),'--design',str(out/'design.json'),
                     '--fixture',str(out/'pre_stored_answers.json'),'--launch',str(out/'launch_rng.json'),'--action',action,'--epochs',str(epochs)]
                if interrupt:cmd+=['--interrupt-after',str(interrupt)]
                result=subprocess.run(cmd,cwd=root/'03_Code',capture_output=True,text=True,timeout=120)
                name=f'worker_{len(commands):02}_{action}.log';(out/name).write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
                commands.append({'command':cmd,'exit_code':result.returncode,'log':name,'intentional_interruption':bool(interrupt)})
                assert (result.returncode!=0 if interrupt else result.returncode==0),result.stderr
            worker('init');worker('collect',interrupt=7);worker('collect');worker('fit')
            for index in range(d['active_learning']['rounds']):worker('select');worker('collect');worker('fit')
            worker('finalize')
            staged=Experiment(out/'subprocess_staged',d,'general',epochs=epochs)
            report['original_vs_subprocess_and_interrupted']=differences(ref['fits'],observed_log(staged))
            for index,pairs in enumerate(ref['active_selections'],1):
                actual=json.loads((staged.dest/'history'/f'round_{index:02}_selection.json').read_text(encoding='utf8'))['pairs']
                assert json.loads(json.dumps(pairs))==actual,'Active pair order differs'
            report['active_pair_order_exact']=True;report['commands']=commands
            for candidate in (e,staged):assert candidate.state()['rng']==ref['rng_final']
            report['final_rng_exact']=True
            report['pseudolabel_count']=len(ref['pseudolabels'])
            final_adapter=json.loads((staged.dest/'history/final_fit.json').read_text(encoding='utf8'))
            pseudo_reference=[(r['a'],r['b'],r['counts'][r['a']],r['counts'][r['b']]) for r in ref['pseudolabels']]
            pseudo_adapter=[(r['option_A']['id'],r['option_B']['id'],r['aux_data']['count_A'],r['aux_data']['count_B']) for r in final_adapter['pseudolabels']]
            assert pseudo_reference==pseudo_adapter
            report['pseudolabel_order_labels_exact']=True
            from svi.analysis import score
            b=load_baseline();g=graph_restore(b,d,ref['graph']);pairs=list(g.holdout_edge_indices)
            rows=[dict(a=a,b=z,order=order,rep=k,**fixture['answers'][f'{a},{z},{order},{k}']) for a,z in pairs for order in ('AB','BA') for k in range(d['K'])]
            pref,diag=aggregate_primary(b,g,pairs,rows,d['K'])
            expected=score(b,g,unpack_utilities(ref['fits'][-1]['utilities']),pref,pairs)
            actual=score(b,g,unpack_utilities(staged.state()['utilities']),pref,pairs)
            max_prediction=max(abs(a['predicted_p_a']-z['predicted_p_a']) for a,z in zip(expected['pairs'],actual['pairs']))
            assert max_prediction<=1e-7 and expected['baseline_metrics']==actual['baseline_metrics']
            report['holdout_prediction_max_abs_difference']=max_prediction
            report['holdout_baseline_scores_exact']=True
            write_json(out/'holdout_predictions_original.json',expected);write_json(out/'holdout_predictions_adapter.json',actual)
            report['initial_components']=d['split']['initial_component_sizes']
            report['fit_count']=len(ref['fits'])
    except Exception:
        import traceback
        stdout.write(traceback.format_exc());exitcode=1
    (out/'stdout.log').write_text(stdout.getvalue(),encoding='utf8');report['exit_code']=exitcode
    write_json(out/'REPORT.json',report);write_json(root/'08_Validation/reference_audit/CPU_EQUIVALENCE_REPORT.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2));return exitcode

if __name__=='__main__':raise SystemExit(main())
