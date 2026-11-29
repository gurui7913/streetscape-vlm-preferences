"""CPU-only protocol guards. No model import, credentials or network I/O."""
from __future__ import annotations
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

PARSER_VERSION = 'strict-choice'

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)

def parse(raw, truncated=False, error=None):
    # Failure categories are exclusive; raw text and finish metadata are retained.
    raw = raw or ''
    if error: status = 'error'
    elif truncated: status = 'truncated'
    elif not raw.strip(): status = 'missing'
    elif raw.strip() in ('A', 'B'): status = 'valid'
    elif len(set(re.findall(r'\b[AB]\b', raw))) > 1: status = 'ambiguous'
    elif re.search(r"cannot|can't|unable|refuse", raw, re.I): status = 'refusal'
    else: status = 'invalid'
    return {'status': status, 'choice': raw.strip() if status == 'valid' else None}

def aggregate(rows, pairs, K):
    indexed = {}
    for row in rows:
        key = (row['a'], row['b'], row['order'], row['rep'])
        if key in indexed: raise ValueError('Duplicate response identity')
        if (row['a'],row['b']) not in pairs or row['order'] not in ('AB','BA') or not 0 <= row['rep'] < K:
            raise ValueError('Unexpected response identity')
        indexed[key] = row
    out = []
    for a,b in pairs:
        item = {'a': a, 'b': b}
        for order in ('AB','BA'):
            counts = Counter(); wins = 0
            for rep in range(K):
                row = indexed.get((a,b,order,rep))
                r = parse(row.get('raw'), row.get('truncated',False), row.get('error')) if row else {'status':'missing','choice':None}
                counts[r['status']] += 1
                if r['status'] == 'valid':
                    wins += (r['choice'] == ('A' if order == 'AB' else 'B'))
            n = counts['valid']
            item[order] = {s: counts[s] for s in ('valid','missing','invalid','ambiguous','refusal','truncated','error')}
            item[order].update(a_wins=wins, expected=K, p_a=wins/n if n else None,
                               concentration=max(wins,n-wins)/n if n else None)
        x,y = item['AB']['p_a'], item['BA']['p_a']
        item['p_a_equal_order'] = (x+y)/2 if x is not None and y is not None else None
        item['order_gap'] = x-y if x is not None and y is not None else None
        out.append(item)
    return out

def canonical(a,b):
    if a == b: raise ValueError('Self pair')
    return tuple(sorted((a,b)))

def components(ids, edges):
    adj = {i:set() for i in ids}
    for a,b in edges:
        if a not in adj or b not in adj: raise ValueError('Unknown node')
        adj[a].add(b); adj[b].add(a)
    remaining = set(ids); result=[]
    while remaining:
        todo=[min(remaining)]; found=set()
        while todo:
            node=todo.pop()
            if node in found: continue
            found.add(node); todo.extend(adj[node]-found)
        remaining -= found; result.append(sorted(found))
    return sorted(result, key=lambda c:(-len(c),c))

def make_split(ids, train, holdout):
    if len(ids)!=len(set(ids)) or len(ids)<2: raise ValueError('Invalid nodes')
    def checked(pairs):
        p=[canonical(*x) for x in pairs]
        if len(p)!=len(set(p)): raise ValueError('Duplicate pair')
        if any(a not in ids or b not in ids for a,b in p): raise ValueError('Unknown node')
        return sorted(p)
    train, holdout = checked(train), checked(holdout)
    if set(train)&set(holdout): raise ValueError('Holdout leakage')
    before=components(ids,train); bridges=[]; forbidden=set(holdout)
    # Deterministic, response-independent lexicographic bridges. No holdout labels.
    while len(cs:=components(ids,train))>1:
        found=None
        for a in cs[0]:
            for group in cs[1:]:
                for b in group:
                    pair=canonical(a,b)
                    if pair not in forbidden: found=pair; break
                if found: break
            if found: break
        if found is None: raise ValueError('Holdout prevents connected training graph')
        train.append(found); bridges.append(found)
    total=len(ids)*(len(ids)-1)//2
    payload={'version':'historical-preview','nodes':list(ids), 'train':sorted(train),
             'holdout':holdout,'bridges':bridges,'initial_component_sizes':[len(c) for c in before],
             'holdout_count':len(holdout),'total_possible_pairs':total,'actual_holdout_fraction':len(holdout)/total,
             'selection':'frozen_preview_plus_lexicographic_bridges; no active learning; no pseudolabels'}
    payload['split_id']=digest(payload)
    return payload

def dataset_manifest(options, root, decode=True):
    root=Path(root).resolve(); ids=[]; points=[]; paths=[]; records=[]
    for o in options:
        p=(root/o['image_path_relative']).resolve()
        if not p.is_relative_to(root): raise ValueError('Image outside data root')
        if decode:
            from PIL import Image
            with Image.open(p) as image: image.verify()
            with Image.open(p) as image: image.load()
        ids.append(o['id']); points.append(o['point_id']); paths.append(o['image_path_relative'])
        records.append({'option':o, 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    for items in (ids, points, paths):
        if len(items)!=len(set(items)): raise ValueError('Duplicate image identity')
    return {'status':'candidate_pending_manual_audit','options_in_order':records,'decode_checked':decode}

def freeze_run(dest, identity):
    dest=Path(dest); path=dest/'run_manifest.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf8'))
        if old != identity: raise ValueError('Run identity mismatch; use a new run root')
    else:
        if dest.exists() and any(dest.iterdir()): raise ValueError('Nonempty run without manifest')
        dest.mkdir(parents=True,exist_ok=True)
        # Exclusive creation: a competing initializer cannot overwrite this identity.
        with path.open('x',encoding='utf8') as f: json.dump(identity,f,ensure_ascii=False,indent=2)
    return dest
