"""Explicit transfer evaluation; the original within-context guard remains intact."""
import math
import random
from svi.protocol import digest, canonical
from svi.fit import predict
from svi.research_design import validate_design, CONTEXTS
from svi.prompt_spec import prompt_fingerprint

def evaluate_transfer(fit,metrics,design,*,source_context,target_context,mode):
    validate_design(design)
    if mode not in ('within_context','cross_context'): raise ValueError('Explicit evaluation mode required')
    if mode=='within_context' and source_context!=target_context: raise ValueError('Within-context mismatch')
    if mode=='cross_context' and (source_context!='general' or target_context not in ('utilitarian','leisure')):
        raise ValueError('Only prespecified general->purpose transfers')
    if not fit.get('frozen') or fit['context']!=source_context or fit['dataset_id']!=design['dataset_id'] or fit['split_id']!=design['split']['split_id']:
        raise ValueError('Frozen source fit identity mismatch')
    if fit['source_prompt_id']!=prompt_fingerprint(source_context,'choice_only')['sha256']:
        raise ValueError('Source prompt mismatch')
    if 'utility_artifact_id' in fit and fit['utility_artifact_id']!=digest({k:v for k,v in fit.items() if k!='utility_artifact_id'}):
        raise ValueError('Source utility artifact modified')
    before=digest(fit); allowed={tuple(p) for p in design['split']['holdout']}; seen=set(); records=[]
    for r in metrics:
        pair=canonical(r['a'],r['b'])
        if tuple((r['a'],r['b']))!=pair or pair not in allowed or pair in seen: raise ValueError('Duplicate/non-holdout/noncanonical pair')
        seen.add(pair)
        if r['context']!=target_context or r['dataset_id']!=design['dataset_id'] or r['model_protocol_id']!=fit['model_protocol_id']:
            raise ValueError('Target context/dataset/model mismatch')
        if r['prompt_id']!=prompt_fingerprint(target_context,'choice_only')['sha256']:
            raise ValueError('Target prompt mismatch')
        p=r['p_a_equal_order']
        if p is None: continue
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid target probability')
        q=max(1e-5,min(1-1e-5,predict(fit['utilities'],*pair)))
        records.append({'a':pair[0],'b':pair[1],'observed_p_a':p,'predicted_p_a':q,
                        'log_loss':-p*math.log(q)-(1-p)*math.log(1-q),
                        'direction_correct':None if p==.5 or q==.5 else (p>.5)==(q>.5),
                        'observed_tie':p==.5,'predicted_tie':q==.5})
    assert digest(fit)==before
    valid=[r['direction_correct'] for r in records if r['direction_correct'] is not None]
    return {'mode':mode,'source_context':source_context,'target_context':target_context,
            'dataset_id':design['dataset_id'],'split_id':design['split']['split_id'],
            'source_fit_sha256':before,'source_prompt_id':fit['source_prompt_id'],
            'target_prompt_ids':sorted({r['prompt_id'] for r in metrics}),
            'model_protocol_id':fit['model_protocol_id'],'evaluated_pairs':len(records),
            'missing_pairs':len(allowed)-len(records),'log_loss':sum(r['log_loss'] for r in records)/len(records) if records else None,
            'accuracy':sum(valid)/len(valid) if valid else None,'accuracy_denominator':len(valid),
            'observed_ties':sum(r['observed_tie'] for r in records),'predicted_ties':sum(r['predicted_tie'] for r in records),
            'pairs':records}

def paired_compare(source,target,bootstrap=2000,seed=42):
    for k in ('target_context','dataset_id','split_id'):
        if source[k]!=target[k]: raise ValueError('Paired target identity mismatch')
    def indexed(report):
        out={(r['a'],r['b']):r for r in report['pairs']}
        if len(out)!=len(report['pairs']): raise ValueError('Duplicate evaluated pair')
        return out
    left,right=indexed(source),indexed(target); keys=sorted(left.keys()&right.keys())
    diffs=[left[k]['log_loss']-right[k]['log_loss'] for k in keys]
    directional=[float(left[k]['direction_correct'])-float(right[k]['direction_correct']) for k in keys
                 if left[k]['direction_correct'] is not None and right[k]['direction_correct'] is not None]
    rng=random.Random(seed)
    draws=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(bootstrap)) if diffs else []
    interval=[draws[int(.025*(len(draws)-1))],draws[int(.975*(len(draws)-1))]] if draws else None
    return {'target_context':source['target_context'],'common_pairs':len(keys),'common_pair_ids':keys,
            'mean_log_loss_difference_source_minus_target':sum(diffs)/len(diffs) if diffs else None,
            'accuracy_difference_source_minus_target':sum(directional)/len(directional) if directional else None,
            'directional_common_denominator':len(directional),'paired_bootstrap_percentile_interval':interval,
            'bootstrap_seed':seed,'bootstrap_repetitions':bootstrap,
            'interpretation':'descriptive pair resampling conditional on fixed shared images and frozen fits; not population CI',
            'pair_log_loss_differences':diffs}
