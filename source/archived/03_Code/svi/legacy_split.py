"""Former preview split constructor; not used by the experiment."""
from svi.protocol import canonical,components,digest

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
