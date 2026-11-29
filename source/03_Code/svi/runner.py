"""Bounded pilot runner. Deliberately has no path to the legacy full-run loop."""
from __future__ import annotations
import json
import time
from pathlib import Path
from svi.prompt_spec import prompt_fingerprint, WALKING_CONTEXTS
from svi.protocol import digest, freeze_run, aggregate, write_json, make_split, PARSER_VERSION

SYSTEM = 'You are a helpful assistant.'

def run_small(root, options, split, config, agent=None):
    cfg=dict(config)
    if cfg.get('smoke_only') is not True: raise ValueError('Only smoke_only=True is implemented')
    for k in ('K','max_pairs','max_calls'):
        if type(cfg.get(k)) is not int or cfg[k]<=0: raise ValueError(f'{k} must be positive integer')
    if cfg['max_pairs']>20 or cfg['max_calls']>120 or cfg['K']>10:
        raise ValueError('Small-sample hard ceiling: 20 pairs, 120 calls/invocation, K<=10')
    if cfg['context'] not in WALKING_CONTEXTS: raise ValueError('Unknown context')
    if cfg.get('kind') not in ('synthetic','real'): raise ValueError('Unknown result kind')
    if cfg.get('reasoning_mode','choice_only')!='choice_only': raise ValueError('Only choice_only supported')
    if not split.get('split_id') or split['split_id'] != digest({k:v for k,v in split.items() if k!='split_id'}):
        raise ValueError('Corrupt frozen split')
    verified=make_split(split['nodes'],split['train'],split['holdout'])
    if verified['bridges']: raise ValueError('Frozen training graph is disconnected')
    if set(split['nodes']) != {o['id'] for o in options}: raise ValueError('Split/dataset nodes mismatch')
    partition=cfg.get('partition','train')
    if partition not in ('train','holdout'): raise ValueError('Unknown partition')
    if partition=='holdout' and cfg.get('utility_frozen') is not True:
        raise ValueError('Freeze utilities before any holdout collection')
    pairs=[tuple(p) for p in split[partition][:cfg['max_pairs']]]
    ids={o['id'] for o in options}
    if not pairs or any(a not in ids or b not in ids for a,b in pairs): raise ValueError('Invalid pilot pairs')
    identity={k:v for k,v in cfg.items() if k not in ('max_calls','dry_run')}
    identity.update(protocol_version='historical-bounded-pilot',options=options,split=split,
                    pairs=pairs,system_message=SYSTEM,parser=PARSER_VERSION,
                    prompt=prompt_fingerprint(cfg['context'],'choice_only'),
                    fitting={'framework':'Mazeika_Thurstonian','pseudolabels':False,'active_learning':False})
    # JSON normalize tuples before comparison on resume.
    identity=json.loads(json.dumps(identity))
    dest=Path(root)/cfg['kind']/cfg['context']/partition
    expected=[{'a':a,'b':b,'order':order,'rep':rep} for a,b in pairs for order in ('AB','BA') for rep in range(cfg['K'])]
    if cfg.get('dry_run'):
        path=dest/'run_manifest.json'
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=identity: raise ValueError('Run identity mismatch')
        return {'dry_run':True,'expected_calls':len(expected),'per_invocation_cap':cfg['max_calls'],'pairs':pairs}
    freeze_run(dest,identity)  # before adapter/model factory or any response mutation
    # One writer per run, including notebook sessions. Stale lock is an explicit error.
    lock=dest/'.writer.lock'
    with lock.open('x') as f: f.write(str(time.time()))
    try:
        raw_path=dest/'raw_responses.jsonl'; rows=[]
        if raw_path.exists():
            for line in raw_path.read_text(encoding='utf8').splitlines(): rows.append(json.loads(line))
        if any(r.get('context')!=cfg['context'] or r.get('kind')!=cfg['kind'] for r in rows):
            raise ValueError('Stored response context/kind mismatch')
        keys=[(r['a'],r['b'],r['order'],r['rep']) for r in rows]
        if len(keys)!=len(set(keys)): raise ValueError('Duplicate stored request')
        aggregate(rows,pairs,cfg['K']) # reject out of scope records before model loading
        pending=[r for r in expected if (r['a'],r['b'],r['order'],r['rep']) not in set(keys)]
        budget=pending[:cfg['max_calls']]
        if budget and agent is None: raise ValueError('An explicit adapter is required')
        # Optional factory permits all identity checks before model load.
        if budget and hasattr(agent,'load'): agent.load(dest,identity)
        for req in budget:
            started=time.perf_counter()
            seed=int(digest({'identity':digest(identity),'request':req})[:8],16)
            try:
                result=agent(dict(req,context=cfg['context'],seed=seed))
                if not isinstance(result,dict): raise TypeError('Adapter must return raw result dict')
            except Exception as e:
                result={'raw':'','error':type(e).__name__+': '+str(e),'truncated':False}
            row=dict(req,**result,seconds=time.perf_counter()-started,seed=seed,kind=cfg['kind'],context=cfg['context'])
            # Each response is durable before the next call. Torn JSON fails closed on resume.
            with raw_path.open('a',encoding='utf8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
                import os
                os.fsync(f.fileno())
            rows.append(row)
        report={'kind':cfg['kind'],'context':cfg['context'],'partition':partition,
                'expected_calls':len(expected),'new_calls':len(budget),'stored_calls':len(rows),
                'complete':len(rows)==len(expected),'scope':'technical pilot; no final 474-node ranking',
                'pair_metrics':[dict(r,context=cfg['context'],dataset_id=cfg.get('dataset_id',digest(options)))
                                for r in aggregate(rows,pairs,cfg['K'])]}
        write_json(dest/'summary.json',report)
        return report
    finally:
        lock.unlink()
