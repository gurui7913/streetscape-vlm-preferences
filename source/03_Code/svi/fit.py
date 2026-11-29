"""Use the preserved Mazeika fitter, with observed-only guarded inputs.

Importing this adapter does not import torch. The original module is loaded by
path because its package initializer imports unrelated API client dependencies.
"""
from __future__ import annotations
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
from svi.protocol import components, canonical, digest

def fit_observed(options, metrics, split, seed=1729, epochs=1000, learning_rate=.01,
                 context='general', dataset_id=None):
    dataset_id=dataset_id or digest(options)
    train={tuple(x) for x in split['train']}; holdout={tuple(x) for x in split['holdout']}
    selected=[]; seen=set()
    for r in metrics:
        pair=canonical(r['a'],r['b'])
        if pair in holdout or pair not in train: raise ValueError('Nontraining edge in fit')
        if r.get('context')!=context or r.get('dataset_id')!=dataset_id:
            raise ValueError('Training metric context/dataset mismatch')
        if pair in seen: raise ValueError('Duplicate fit edge')
        seen.add(pair)
        p=r['p_a_equal_order']
        if p is None: continue  # no half-votes for missing observations
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid probability')
        selected.append(r)
    ids=[o['id'] for o in options]
    if len(components(ids,[(r['a'],r['b']) for r in selected]))!=1:
        raise ValueError('Observed training graph disconnected; no common ranking')
    import torch
    torch.manual_seed(seed)
    spec=importlib.util.spec_from_file_location('svi_preserved_mazeika_utils',
        Path(__file__).resolve().parents[1]/'compute_utilities/utility_models/thurstonian/utils.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    byid={o['id']:o for o in options}
    graph=SimpleNamespace(options=options,edges={i:SimpleNamespace(option_A=byid[r['a']],
         option_B=byid[r['b']],probability_A=r['p_a_equal_order']) for i,r in enumerate(selected)})
    utilities,loss,accuracy=module.fit_thurstonian_model(graph,num_epochs=epochs,learning_rate=learning_rate)
    clean={str(k):{n:float(v) for n,v in u.items()} for k,u in utilities.items()}
    if any(not math.isfinite(v) for u in clean.values() for v in u.values()): raise ValueError('Nonfinite fit')
    return {'utilities':clean,'training_log_loss':float(loss),'training_accuracy_ties_as_A':float(accuracy),
            'split_id':split['split_id'],'context':context,'dataset_id':dataset_id,
            'options_sha256':digest(options),'training_metrics_sha256':digest(metrics),
            'fit_seed':seed,'epochs':epochs,'learning_rate':learning_rate,'pseudolabels':False,
            'observed_training_edges':len(selected),'torch_version':torch.__version__,
            'fitter':'preserved Mazeika fit_thurstonian_model; equal-order observed edge probabilities'}

def predict(utilities,a,b):
    x,y=utilities[str(a)],utilities[str(b)]
    z=(x['mean']-y['mean'])/math.sqrt(x['variance']+y['variance']+1e-5)
    return .5*(1+math.erf(z/math.sqrt(2)))

def evaluate_frozen(fit, metrics, split, context='general', dataset_id=None):
    """Evaluation consumes frozen utilities; cannot modify graph or select edges."""
    if fit.get('split_id')!=split['split_id'] or fit.get('context')!=context:
        raise ValueError('Frozen utilities split/context mismatch')
    dataset_id=dataset_id or fit.get('dataset_id')
    if dataset_id!=fit.get('dataset_id'): raise ValueError('Frozen utilities dataset mismatch')
    allowed={tuple(p) for p in split['holdout']}; records=[]; seen=set()
    for r in metrics:
        pair=canonical(r['a'],r['b'])
        if pair not in allowed: raise ValueError('Evaluation pair is not holdout')
        if pair in seen: raise ValueError('Duplicate evaluation pair')
        seen.add(pair)
        if r.get('context')!=context or r.get('dataset_id')!=dataset_id:
            raise ValueError('Evaluation metric context/dataset mismatch')
        p=r['p_a_equal_order']
        if p is None: continue
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid observed probability')
        q=max(1e-5,min(1-1e-5,predict(fit['utilities'],r['a'],r['b'])))
        records.append({'a':r['a'],'b':r['b'],'observed_p_a':p,'predicted_p_a':q,
                        'log_loss':-p*math.log(q)-(1-p)*math.log(1-q),
                        'observed_tie':p==.5,'predicted_tie':q==.5,
                        'direction_correct':None if p==.5 or q==.5 else (p>.5)==(q>.5)})
    directional=[r['direction_correct'] for r in records if r['direction_correct'] is not None]
    return {'evaluated_pairs':len(records),'pairs_missing_both_orders':len(metrics)-len(records),
            'log_loss':sum(r['log_loss'] for r in records)/len(records) if records else None,
            'chance_log_loss':math.log(2),'directional_denominator':len(directional),
            'observed_ties':sum(r['observed_tie'] for r in records),
            'predicted_ties':sum(r['predicted_tie'] for r in records),
            'directional_accuracy':sum(directional)/len(directional) if directional else None,'pairs':records}
