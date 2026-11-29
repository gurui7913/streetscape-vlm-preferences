"""Ranking and paired comparisons used by the recorded experiment."""
import random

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

