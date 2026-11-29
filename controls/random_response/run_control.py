"""Random-response negative control. Never imports a VLM or edits real data."""
from pathlib import Path
import asyncio, contextlib, csv, hashlib, json, math, random, sys, time, traceback
import numpy as np
import torch

B=Path(__file__).resolve().parents[2]
Q=B/'04_analysis/random_response_control'
sys.path.insert(0,str(B/'01_experiment/03_Code'))
from svi.baseline import load_baseline,graph_restore,graph_dump,pack_utilities
from svi.random_state import capture

def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def intact():
    rows=json.loads((Q/'INPUT_MANIFEST.json').read_text(encoding='utf-8'))
    changed=[r['path'] for r in rows if checksum(Path(r['path']))!=r['sha256']]
    assert not changed,changed
    return {'checked':len(rows),'changed':changed}

def run_one(index,coin_seed,fit_seed,d):
    dest=Q/f'replicate_{index:02}';dest.mkdir()
    coin=random.Random(coin_seed)
    random.seed(fit_seed);np.random.seed(fit_seed);torch.manual_seed(fit_seed)
    b=load_baseline();g=graph_restore(b,d);hold=list(map(tuple,d['split']['holdout']))
    assert set(hold)==g.holdout_edge_indices
    initial=list(map(tuple,d['split']['initial_pairs']))
    assert len(initial)==30 and set(initial)<=g.training_edges_pool
    # Supply the same frozen initial comparisons; no answer-dependent redraw.
    def frozen_initial(degree=2,seed=None):
        assert degree==2 and seed is None
        return list(initial)
    g.sample_regular_graph=frozen_initial
    record={'fits':[],'selections':[],'pseudolabels':[],'coin_seed':coin_seed,'fit_start_seed':fit_seed}
    raw=[];phase='train'
    source_fit=b['fit_thurstonian_model'];source_choose=b['generate_additional_pairs'];source_labels=b['generate_pseudolabels']
    def fitting(graph,num_epochs=1000,learning_rate=.01):
        assert num_epochs==1000 and learning_rate==.01
        assert not (set(graph.edges)&set(hold))
        before=capture();u,loss,acc=source_fit(graph,num_epochs,learning_rate)
        assert math.isfinite(loss) and math.isfinite(acc)
        assert all(math.isfinite(float(v)) for uv in u.values() for v in uv.values())
        assert all(float(uv['variance'])>0 for uv in u.values())
        row={'stage':len(record['fits']),'graph':graph_dump(graph),'utilities':pack_utilities(u),
             'training_log_loss':float(loss),'training_accuracy':float(acc),'rng_before':before,'rng_after':capture()}
        record['fits'].append(row);save(dest/f'fit_{row["stage"]:02}.json',row)
        return u,loss,acc
    def selecting(*args,**kwargs):
        assert kwargs.get('seed') is None
        pairs=source_choose(*args,**kwargs)
        assert not(set(pairs)&set(hold))
        record['selections'].append({'pairs':pairs,'rng_after':capture()})
        return pairs
    def labeling(*args,**kwargs):
        labels=source_labels(*args,**kwargs)
        assert not(set(labels)&set(hold))
        record['pseudolabels']=[{'a':a,'b':z,'counts':counts} for (a,z),counts in labels.items()]
        return labels
    async def responses(agent,prompts,system_message=None,K=10,**kwargs):
        assert K==10
        out={i:[] for i in range(len(prompts))}
        for rep in range(K):
            for i,prompt in enumerate(prompts):
                x,y=map(int,prompt.split('|'));a,z=sorted((x,y))
                # Exactly one independent fair-coin draw per displayed response.
                answer='A' if coin.random()<.5 else 'B'
                out[i].append(answer)
                raw.append({'partition':phase,'round':len(record['fits']), 'a':a,'b':z,
                            'order':'AB' if x==a else 'BA','rep':rep,'raw':answer})
        return out
    b.update(fit_thurstonian_model=fitting,generate_additional_pairs=selecting,
             generate_pseudolabels=labeling,generate_responses=responses)
    p=d['active_learning']
    model=b['ThurstonianActiveLearningUtilityModel'](unparseable_mode='distribution',
        comparison_prompt_template='{option_A}|{option_B}',system_message='You are a helpful assistant.',
        with_reasoning=False,num_epochs=1000,learning_rate=.01,edge_multiplier=p['edge_multiplier'],
        degree=p['degree'],num_edges_per_iteration=p['pairs_per_round'],P=p['P'],Q=p['Q'],
        use_pseudolabels=True,pseudolabel_confidence_threshold=.95,seed=None,K=10,include_flipped=True)
    utilities,train_metrics=asyncio.run(model.fit(g,None))
    assert len(record['fits'])==16 and len(record['selections'])==14
    frozen=pack_utilities(utilities);save(dest/'FROZEN_UTILITIES.json',frozen)
    train_graph=graph_dump(g)
    observed=[r for r in train_graph if not r['aux_data'].get('is_pseudolabel',False)]
    assert len(observed)==310 and len(raw)==6200
    assert len({(r['a'],r['b']) for r in raw})==310
    phase='holdout'
    _,prompts,mapping=g.generate_prompts(hold,'{option_A}|{option_B}',include_flipped=True)
    processed=asyncio.run(model._gather_preference_data(g,None,prompts,mapping))
    assert len(processed)==21
    g.add_edges(processed)
    metrics=b['evaluate_thurstonian_model'](g,utilities,hold)
    ys=np.array([g.edges[p].probability_A for p in hold])
    pred=[]
    for a,z in hold:
        u,v=utilities[a],utilities[z]
        # Independent math.erf cross-check of the official normal-CDF evaluator.
        score=float((u['mean']-v['mean'])/np.sqrt(u['variance']+v['variance']+1e-5))
        pred.append(.5*(1+math.erf(score/math.sqrt(2))))
    pred=np.array(pred);clipped=np.clip(pred,1e-5,1-1e-5)
    loss=float(-np.mean(ys*np.log(clipped)+(1-ys)*np.log(1-clipped)))
    acc=float(np.mean((pred>=.5)==(ys>=.5)))
    assert abs(loss-metrics['log_loss'])<2e-6 and abs(acc-metrics['accuracy'])<1e-12
    no_tie=ys!=.5
    assert frozen==pack_utilities(utilities)
    assert len(raw)==6620 and len({(r['partition'],r['round'],r['a'],r['b'],r['order'],r['rep']) for r in raw})==6620
    counts={}
    for r in raw:
        key=(r['partition'],r['a'],r['b'],r['order']);counts[key]=counts.get(key,0)+1
    assert set(counts.values())=={10}
    with (dest/'RANDOM_RESPONSES.jsonl').open('w',encoding='utf-8') as f:
        for row in raw:f.write(json.dumps(row)+'\n')
    save(dest/'SELECTIONS.json',record['selections']);save(dest/'PSEUDOLABELS.json',record['pseudolabels'])
    save(dest/'HELDOUT_PREDICTIONS.json',[{'a':a,'b':z,'observed':float(y),'predicted':float(pr)} for (a,z),y,pr in zip(hold,ys,pred)])
    row={'replicate':index,'coin_seed':coin_seed,'fit_start_seed':fit_seed,'synthetic_answers':len(raw),
         'training_pairs':310,'holdout_pairs':21,'pseudolabel_pairs':len(record['pseudolabels']),
         'log_loss':metrics['log_loss'],'accuracy':metrics['accuracy'],'correct':int(round(21*metrics['accuracy'])),
         'ties':int(np.sum(~no_tie)),'accuracy_excluding_ties':float(np.mean((pred[no_tie]>=.5)==(ys[no_tie]>=.5))),
         'heldout_pooled_majority_share':float(np.maximum(ys,1-ys).mean()),
         'training_pooled_majority_share':float(np.mean([max(r['probability_A'],1-r['probability_A']) for r in observed]))}
    save(dest/'RESULT.json',row);return row

def main():
    if (Q/'COMPLETE.json').exists():raise RuntimeError('Already complete; preserve results')
    protocol=json.loads((Q/'PROTOCOL.json').read_text());d=json.loads((Q/'DESIGN.json').read_text())
    assert protocol['replicates']==10 and protocol['coin_seeds']==list(range(10001,10011))
    torch.set_num_threads(1)
    save(Q/'ENVIRONMENT.json',{'python':sys.version,'executable':sys.executable,'torch':torch.__version__,
        'numpy':np.__version__,'gpu_used':False,'model_calls':0,'note':'CPU environment differs from original Colab; independent simulated control, not a real-data replacement',
        'protocol_sha256':checksum(Q/'PROTOCOL.json'),'script_sha256':checksum(Path(__file__))})
    intact();results=[];start=time.time()
    for i,(c,f) in enumerate(zip(protocol['coin_seeds'],protocol['fit_start_seeds']),1):
        print('Starting replicate',i,flush=True)
        with (Q/f'replicate_{i:02}_FIT.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):row=run_one(i,c,f,d)
        results.append(row);print(json.dumps(row),flush=True)
        with (Q/'RESULTS.csv').open('w',newline='',encoding='utf-8-sig') as out:
            w=csv.DictWriter(out,fieldnames=list(row));w.writeheader();w.writerows(results)
    summary={k:{'mean':float(np.mean([r[k] for r in results])),'min':min(r[k] for r in results),'max':max(r[k] for r in results)}
             for k in ['accuracy','accuracy_excluding_ties','log_loss','heldout_pooled_majority_share','training_pooled_majority_share','pseudolabel_pairs']}
    save(Q/'SUMMARY.json',summary);save(Q/'INPUT_INTEGRITY_AFTER.json',intact())
    save(Q/'COMPLETE.json',{'replicates':10,'fits':160,'synthetic_responses':sum(r['synthetic_answers'] for r in results),
        'all_runs_retained':True,'real_model_calls':0,'gpu_used':False,'original_inputs_unchanged':True,'seconds':time.time()-start})
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        (Q/'FAILURE.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
