"""CPU-only post-hoc diagnostics. Never invokes a model or changes research artifacts."""
from pathlib import Path
import sys,os,json,csv,math,random,hashlib,contextlib,datetime,platform,time
os.environ['CUDA_VISIBLE_DEVICES']=''
B=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'01_experiment/03_Code'))
import numpy as np,torch,networkx
from svi.baseline import load_baseline,unpack_utilities,pack_utilities
from svi.analysis_metrics import ranks,spearman
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def csvwrite(name,rows):
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def loss(q,p):
    q=np.clip(np.asarray(q,dtype=np.float64),1e-5,1-1e-5);p=np.asarray(p)
    assert np.isfinite(q).all() and np.isfinite(p).all()
    return float(np.mean(-p*np.log(q)-(1-p)*np.log(1-q)))
def score(q,p):
    q=np.clip(np.asarray(q),1e-5,1-1e-5);p=np.asarray(p);keep=p!=.5
    return {'accuracy':float(np.mean((q>=.5)==(p>=.5))),'log_loss':loss(q,p),
            'accuracy_excluding_observed_ties':float(np.mean((q[keep]>=.5)==(p[keep]>=.5))),
            'observed_ties':int(sum(~keep)),'test_pairs':len(p)}
def probabilities(u,records):
    aa=[r['a'] for r in records];zz=[r['b'] for r in records]
    ma=np.array([u[i]['mean'] for i in aa]);mb=np.array([u[i]['mean'] for i in zz]);va=np.array([u[i]['variance'] for i in aa]);vb=np.array([u[i]['variance'] for i in zz])
    return np.clip(torch.distributions.Normal(0,1).cdf(torch.tensor((ma-mb)/np.sqrt(va+vb+1e-5))).numpy(),1e-5,1-1e-5)
def makegraph(options,records):
    # The original fitter consumes options and insertion-ordered edges only.
    # Rebuild that exact fixed input without executing random splitting or active learning.
    from types import SimpleNamespace
    edges={}
    for r in records:
        key=(r['option_A']['id'],r['option_B']['id']);assert key not in edges
        edges[key]=SimpleNamespace(option_A=r['option_A'],option_B=r['option_B'],probability_A=r['probability_A'])
    return SimpleNamespace(options=options,edges=edges)

def main():
    if (O/'COMPLETE.json').exists():raise RuntimeError('Completed diagnostics already exist; do not overwrite')
    protocol=read(O/'PROTOCOL.json');manifest=read(O/'INPUT_MANIFEST_BEFORE.json')
    assert hashlib.sha256((O/'PROTOCOL.json').read_bytes()).hexdigest()==manifest['protocol_sha256']
    for row in manifest['files']:assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    write(O/'ENVIRONMENT.json',{'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'numpy':np.__version__,'networkx':networkx.__version__,'platform':platform.platform(),'cuda_visible':os.environ['CUDA_VISIBLE_DEVICES'],'threads':1,'note':'CPU environment differs from original Colab; not bitwise reproduction','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    data=read(B/'05_results/02_analysis_exports/analysis_bootstrap_2000.json');design=read(B/'05_results/03_protocol/frozen_design.json');base=load_baseline();fitter=base['fit_thurstonian_model']
    observed={};final={};constant={}
    for c in protocol['contexts']:
        h=B/'05_results/01_raw_records'/c/'history';observed[c]=read(h/'round_14_fit.json');final[c]=read(h/'final_fit.json')
        graph=observed[c]['graph_after'];assert len(graph)==310
        vals=[r['probability_A'] if r['option_A']['id']<r['option_B']['id'] else 1-r['probability_A'] for r in graph]
        assert all(r['aux_data']['total_responses']==20 for r in graph)
        constant[c]=sum(vals)/len(vals)
    comparisons=[(c,c) for c in protocol['contexts']]+[('general',c) for c in ['utilitarian','leisure']]
    baseline_rows=[]
    for source,target in comparisons:
        ev=data['variants']['final']['evaluations'][f'{source}_to_{target}'];pp=[r['target_primary_p_a'] for r in ev['pairs']]
        assert len(pp)==21 and all(r['a']<r['b'] for r in ev['pairs'])
        for name,value in [('uninformative',.5),('training_constant',constant[source])]:
            baseline_rows.append(dict(source=source,target=target,method=name,constant_probability=value,**score([value]*21,pp)))
        baseline_rows.append(dict(source=source,target=target,method='saved_original_final',constant_probability='',**score([r['predicted_p_a'] for r in ev['pairs']],pp)))
    csvwrite('BASELINE_COMPARISON.csv',baseline_rows)
    write(O/'BASELINE_RULE_VALUES.json',constant)
    # Known-parameter checks catch orientation/numeric errors without fitting.
    u={1:{'mean':np.float32(0),'variance':np.float32(1)},2:{'mean':np.float32(0),'variance':np.float32(1)}}
    assert probabilities(u,[{'a':1,'b':2}])[0]==.5
    u[1]['mean']=np.float32(.3);q=probabilities(u,[{'a':1,'b':2},{'a':2,'b':1}]);assert abs(sum(q)-1)<1e-6
    # Independent math.erf cross-check against stored original predictions.
    for c in protocol['contexts']:
        uu=unpack_utilities(final[c]['utilities']);ev=data['variants']['final']['evaluations'][c+'_to_'+c]
        for r in ev['pairs']:
            i,j=r['a'],r['b'];z=(float(uu[i]['mean'])-float(uu[j]['mean']))/math.sqrt(float(uu[i]['variance'])+float(uu[j]['variance'])+1e-5)
            q=max(1e-5,min(1-1e-5,.5*(1+math.erf(z/math.sqrt(2)))))
            assert abs(q-r['predicted_p_a'])<2e-6
    write(O/'NUMERIC_CHECKS.json',{'equal_mean_half':True,'swapped_pair_complement':True,'saved_predictions_match_independent_erf_tolerance':2e-6})
    fits=[];all_utilities=[];rank_rows=[];budgets=[];traces=[]
    for c in protocol['contexts']:
        ev=data['variants']['final']['evaluations'][c+'_to_'+c];rr=ev['pairs'];truth=[r['target_primary_p_a'] for r in rr]
        hold={tuple(p) for p in design['split']['holdout']}
        for variant in protocol['fits']['graphs']:
            saved=observed[c] if variant=='observed' else final[c];records=saved['graph_after'];assert not ({(r['option_A']['id'],r['option_B']['id']) for r in records}&hold)
            g=makegraph(design['options'],records);original=unpack_utilities(saved['utilities']);original_r=ranks(original)
            for seed in protocol['fits']['seeds']:
                for epochs in protocol['fits']['epochs']:
                    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                    trace=[]
                    def global_trace(frame,event,arg):
                        if event=='call' and frame.f_code is fitter.__code__:return local_trace
                    def local_trace(frame,event,arg):
                        if event=='line' and frame.f_lineno==87:
                            epoch=int(frame.f_locals['epoch']);v=float(frame.f_locals['loss'].detach())
                            if not math.isfinite(v):raise RuntimeError(f'Nonfinite loss {c}/{variant}/{seed}/{epochs}/{epoch}')
                            trace.append(v)
                        return local_trace
                    print(f'START {c} {variant} seed={seed} epochs={epochs}',flush=True)
                    started=time.monotonic()
                    with (O/'FITTER_OUTPUT.log').open('a',encoding='utf8') as log,contextlib.redirect_stdout(log):
                        log.write(f'\n{c} {variant} seed={seed} epochs={epochs}\n');sys.settrace(global_trace)
                        try:u,training_loss,training_accuracy=fitter(g,num_epochs=epochs,learning_rate=.01)
                        finally:sys.settrace(None)
                    assert len(trace)==epochs,(len(trace),epochs)
                    assert all(math.isfinite(float(x[k])) for x in u.values() for k in ['mean','variance']) and all(x['variance']>0 for x in u.values())
                    pred=probabilities(u,rr);newr=ranks(u);rho=spearman(original_r,newr)
                    row=dict(context=c,graph=variant,seed=seed,epochs=epochs,training_edges=len(records),training_loss=float(training_loss),training_accuracy=float(training_accuracy),rank_spearman_vs_saved=rho,max_rank_shift_vs_saved=max(abs(newr[i]-original_r[i]) for i in newr),max_probability_shift_vs_saved=float(max(abs(pred-probabilities(original,rr)))),tail_100_loss_change=trace[-1]-trace[-100],completed_epochs=len(trace),seconds=time.monotonic()-started,**score(pred,truth))
                    fits.append(row);all_utilities.append(dict(context=c,graph=variant,seed=seed,epochs=epochs,utilities=pack_utilities(u),heldout_predictions=[float(v) for v in pred]));traces.append(dict(context=c,graph=variant,seed=seed,epochs=epochs,loss=trace))
                    for i in newr:rank_rows.append(dict(context=c,graph=variant,seed=seed,epochs=epochs,image_id=i,rank=float(newr[i]),saved_rank=float(original_r[i])))
                    with (O/'FIT_RECORDS.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                    print('DONE',json.dumps(row),flush=True)
    for c in protocol['contexts']:
        for variant in protocol['fits']['graphs']:
            for seed in protocol['fits']['seeds']:
                rows=[r for r in fits if r['context']==c and r['graph']==variant and r['seed']==seed];a,z=sorted(rows,key=lambda r:r['epochs'])
                ua,uz=[unpack_utilities(r['utilities']) for r in all_utilities if r['context']==c and r['graph']==variant and r['seed']==seed]
                ra,rz=ranks(ua),ranks(uz)
                budgets.append(dict(context=c,graph=variant,seed=seed,training_loss_2000_minus_1000=z['training_loss']-a['training_loss'],test_loss_2000_minus_1000=z['log_loss']-a['log_loss'],rank_spearman_1000_vs_2000=spearman(ra,rz),max_rank_shift_1000_vs_2000=max(abs(ra[i]-rz[i]) for i in ra)))
    csvwrite('FIT_SUMMARY.csv',fits);csvwrite('IMAGE_RANKS.csv',rank_rows);csvwrite('BUDGET_COMPARISON.csv',budgets);write(O/'ALL_FITTED_UTILITIES.json',all_utilities);write(O/'LOSS_TRACES.json',traces)
    changed=[r['path'] for r in manifest['files'] if hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']]
    write(O/'INPUT_INTEGRITY_AFTER.json',{'checked':len(manifest['files']),'changed':changed});assert not changed
    write(O/'COMPLETE.json',{'fits':len(fits),'baselines':len(baseline_rows),'all_epochs_completed':True,'source_inputs_unchanged':True,'model_calls':0,'gpu_used':False,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
if __name__=='__main__':main()
