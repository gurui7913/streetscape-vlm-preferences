"""Diagnostics around the unchanged historical Mazeika optimization function."""
import math
import sys
from pathlib import Path
from svi.fit import fit_observed, predict
from svi.protocol import digest
from svi.research_design import validate_design
from svi.prompt_spec import prompt_fingerprint

def ranks(utilities):
    # Midranks for exact ties, highest mean has rank1.
    ordered=sorted(utilities,key=lambda i:(-utilities[i]['mean'],i)); result={}; cursor=0
    while cursor<len(ordered):
        end=cursor+1
        while end<len(ordered) and utilities[ordered[end]]['mean']==utilities[ordered[cursor]]['mean']: end+=1
        for key in ordered[cursor:end]:result[key]=(cursor+1+end)/2
        cursor=end
    return result

def spearman(a,b):
    import numpy as np
    keys=sorted(set(a)&set(b))
    x=np.array([a[k] for k in keys]); y=np.array([b[k] for k in keys])
    if len(keys)<2 or x.std()==0 or y.std()==0:return None
    return float(np.corrcoef(x,y)[0,1])

def diagnostic_fit(design,metrics,*,context,seeds=(1729,1730,1731),epochs=1000,learning_rate=.01):
    validate_design(design)
    if not metrics: raise ValueError('No training metrics')
    expected_prompt=prompt_fingerprint(context,'choice_only')['sha256']
    if {r['prompt_id'] for r in metrics}!={expected_prompt}: raise ValueError('Training prompt mismatch')
    protocols={r['model_protocol_id'] for r in metrics}
    if len(protocols)!=1: raise ValueError('Mixed model protocols')
    options=[r['option'] for r in design['images']]
    # Import before tracing, so unrelated package initialization is not traced.
    import torch
    filename=str(Path(__file__).resolve().parents[1]/'compute_utilities/utility_models/thurstonian/utils.py')
    candidates=[]; starts=[]
    for seed in seeds:
        trace=[]; seen=set()
        def tracer(frame,event,arg):
            if frame.f_code.co_filename!=filename:return None
            if event=='line':
                # This source line executes once per epoch after the current loss is calculated.
                import linecache
                if linecache.getline(filename,frame.f_lineno).strip()=='loss.backward()':
                    epoch=frame.f_locals['epoch']
                    if epoch not in seen:
                        seen.add(epoch);trace.append(float(frame.f_locals['loss'].detach()))
            return tracer
        old_trace=sys.gettrace()
        try:
            sys.settrace(tracer)
            fit=fit_observed(options,metrics,design['split'],seed=seed,epochs=epochs,
                             learning_rate=learning_rate,context=context,dataset_id=design['dataset_id'])
        finally:sys.settrace(old_trace)
        tail=trace[-min(100,len(trace)):]
        change=abs(tail[-1]-tail[0]) if tail else None
        starts.append({'seed':seed,'epochs_observed':len(trace),'training_loss':fit['training_log_loss'],
                       'loss_trace':trace,'last_window_abs_loss_change':change,
                       'plateau_heuristic':bool(change is not None and change<1e-4),
                       'finite':math.isfinite(fit['training_log_loss'])})
        candidates.append(fit)
    if not candidates: raise ValueError('At least one prespecified fit seed required')
    best=min(candidates,key=lambda f:f['training_log_loss']); u=best['utilities']
    import numpy as np
    valid=[r for r in metrics if r['p_a_equal_order'] is not None]
    keys=sorted(u,key=int); ix={int(k):i for i,k in enumerate(keys)}; jac=[]
    for r in valid:
        a,b=r['a'],r['b'];x,y=u[str(a)],u[str(b)];v=x['variance']+y['variance']+1e-5
        delta=x['mean']-y['mean'];sd=math.sqrt(v);z=delta/sd
        phi=math.exp(-.5*z*z)/math.sqrt(2*math.pi);row=np.zeros(2*len(keys))
        row[ix[a]]=phi/sd;row[ix[b]]=-phi/sd
        row[len(keys)+ix[a]]=-phi*delta*x['variance']/(2*v**1.5)
        row[len(keys)+ix[b]]=-phi*delta*y['variance']/(2*v**1.5)
        jac.append(row)
    singular=np.linalg.svd(np.array(jac),compute_uv=False)
    threshold=float(singular[0])*1e-6 if len(singular) else 0
    nonzero=singular[singular>threshold]; rank=int(len(nonzero)); expected=2*len(keys)-2
    rank_agreement=[spearman(ranks(best['utilities']),ranks(f['utilities'])) for f in candidates]
    pred_spreads=[]
    for r in valid:
        ps=[predict(f['utilities'],r['a'],r['b']) for f in candidates];pred_spreads.append(max(ps)-min(ps))
    variances=[x['variance'] for x in u.values()]
    flags=[]
    if not all(s['plateau_heuristic'] for s in starts):flags.append('not_all_starts_reach_prespecified_loss_plateau_heuristic')
    if rank<expected:flags.append('additional_predictive_jacobian_rank_deficiency')
    if max(pred_spreads,default=0)>.05:flags.append('initialization_prediction_sensitivity_over_0.05')
    if min(variances)<1e-6 or max(variances)>1e6:flags.append('variance_outside_diagnostic_bounds')
    best.update(frozen=True,model_protocol_id=next(iter(protocols)),source_prompt_id=expected_prompt,
                design_id=design['design_id'],fit_selection='lowest_training_loss_only',
                training_constant_probability=sum(r['p_a_equal_order'] for r in valid)/len(valid),
                diagnostics={'starts':starts,'selected_seed':best['fit_seed'],'flags':flags,
                    'training_valid_edges':len(valid),'training_invalid_edges':len(metrics)-len(valid),
                    'variance_range':[min(variances),max(variances)],'variance_diagnostic_bounds':[1e-6,1e6],
                    'predictive_jacobian':{'rank':rank,'max_after_location_scale_invariance':expected,
                        'relative_tolerance':1e-6,'singular_values':singular.tolist(),
                        'nonzero_condition_number':float(nonzero[0]/nonzero[-1]) if len(nonzero) else None,
                        'note':'local sensitivity diagnostic; not proof of variance identifiability or a confidence interval'},
                    'rank_spearman_vs_selected_start':rank_agreement,'max_training_prediction_spread':max(pred_spreads,default=0),
                    'status':'diagnostic_flags_present' if flags else 'no_flags_under_prespecified_heuristics',
                    'holdout_used':False})
    best['utility_artifact_id']=digest(best)
    return best
