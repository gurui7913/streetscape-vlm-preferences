"""Pre-outcome spatial coverage selection and human-review freeze."""
import copy
import itertools
import math
import random
from svi.protocol import digest, components

CONTEXTS=('general','utilitarian','leisure')

def candidate_design(pool,n=30,selection_seed=1729,split_seed=42):
    if n not in (20,30) or len(pool)<n: raise ValueError('Only predeclared20/30 image pilot versions')
    pool=sorted(copy.deepcopy(pool),key=lambda r:r['option']['point_id'])
    for key in ('id','point_id','image_path_relative'):
        values=[r['option'][key] for r in pool]
        if len(values)!=len(set(values)): raise ValueError('Duplicate sampling identity')
    lat0=sum(float(r['latitude']) for r in pool)/len(pool)
    xy=[(float(r['longitude'])*111320*math.cos(math.radians(lat0)),float(r['latitude'])*111320) for r in pool]
    if not all(math.isfinite(v) for p in xy for v in p): raise ValueError('Nonfinite coordinates')
    rng=random.Random(selection_seed); selected=[rng.randrange(len(pool))]
    remaining=set(range(len(pool)))-set(selected)
    while len(selected)<n:
        def score(i): return (min((xy[i][0]-xy[j][0])**2+(xy[i][1]-xy[j][1])**2 for j in selected),-i)
        chosen=max(remaining,key=score); selected.append(chosen); remaining.remove(chosen)
    images=[pool[i] for i in selected]; ids=sorted(r['option']['id'] for r in images)
    pairs=list(itertools.combinations(ids,2)); h=60 if n==30 else 30
    ring=ids[:];random.Random(selection_seed+1).shuffle(ring)
    initial=sorted({tuple(sorted((ring[i],ring[(i+1)%n]))) for i in range(n)})
    test=sorted(random.Random(split_seed).sample(sorted(set(pairs)-set(initial)),h)); train=sorted(set(pairs)-set(test))
    if len(components(ids,train))!=1: raise ValueError('Predeclared split seed produced disconnected training graph')
    split={'version':'historical-shared-holdout','nodes':ids,'train':train,'holdout':test,'seed':split_seed,
           'rule':'seeded holdout excludes frozen seeded connected ring; no output-informed selection', 'initial_pairs':initial}
    split['split_id']=digest(split)
    result={'version':f'historical-sample-{n}','status':'candidate_pending_manual_review','images':images,
            'selection':{'rule':'seeded_start_then_farthest_minimum_projected_distance','seed':selection_seed,
                         'pool_sha256':digest(pool),'pool_count':len(pool),'not_statistically_representative':True},
            'n':n,'K':10,'contexts':list(CONTEXTS),'split':split,
            'active_learning':{'rounds':3 if n==30 else 2,'pairs_per_round':20 if n==30 else 15,'P':10.,'Q':20.,'seed':1729},
            'pseudolabels':{'enabled':True,'threshold':.95,'counts_per_pair':1,'fit_once_after_last_active_round':True},
            'fitting':{'seeds':[1729,1730,1731],'epochs':1000,'learning_rate':.01,'selection':'lowest_training_loss_only'},
            'total_calls':((n+(3*20 if n==30 else 2*15))+h)*20*3,
            'dataset_id':digest(images),'protocol':{'model':'Qwen/Qwen2.5-VL-7B-Instruct',
                'revision':'cc594898137f460bfe9f0759e9844b3ce807cfb5','temperature':1.,'do_sample':True,
                'max_new_tokens':10,'reasoning_mode':'choice_only','active_learning':True,'pseudolabels':True}}
    result['design_id']=digest(result)
    return result

def validate_design(d,require_frozen=False):
    if d['design_id']!=digest({k:v for k,v in d.items() if k!='design_id'}): raise ValueError('Design identity mismatch')
    if d['dataset_id']!=digest(d['images']): raise ValueError('Dataset identity mismatch')
    s=d['split']
    if s['split_id']!=digest({k:v for k,v in s.items() if k!='split_id'}): raise ValueError('Split identity mismatch')
    n=d['n']; ids=sorted(r['option']['id'] for r in d['images'])
    if n not in (20,30) or len(ids)!=n or len(set(ids))!=n or ids!=s['nodes']: raise ValueError('Invalid nodes')
    train=[tuple(p) for p in s['train']]; test=[tuple(p) for p in s['holdout']]
    allpairs=set(itertools.combinations(ids,2))
    if set(train)&set(test) or len(train)!=len(set(train)) or len(test)!=len(set(test)):
        raise ValueError('Duplicate or leaked pair')
    if set(train)|set(test)!=allpairs or len(test)!=(60 if n==30 else 30): raise ValueError('Incomplete all-pairs split')
    if len(components(ids,train))!=1: raise ValueError('Disconnected training design')
    initial=[tuple(p) for p in s['initial_pairs']]
    if len(initial)!=n or not set(initial).issubset(set(train)) or len(components(ids,initial))!=1:raise ValueError('Invalid sparse initial graph')
    expected_calls=((n+(3*20 if n==30 else 2*15))+(60 if n==30 else 30))*20*3
    policy=d['active_learning']
    if policy['rounds']!=(3 if n==30 else 2) or policy['pairs_per_round']!=(20 if n==30 else 15):
        raise ValueError('Predeclared active-learning budget changed')
    actual_calls=(len(initial)+policy['rounds']*policy['pairs_per_round']+len(test))*20*3
    if actual_calls!=d['total_calls'] or len(train)-len(initial)-policy['rounds']*policy['pairs_per_round']<=0:
        raise ValueError('Actual budget mismatch or no unqueried pseudolabel candidates')
    if not d['pseudolabels']['enabled'] or d['pseudolabels']['threshold']!=.95:
        raise ValueError('Final pseudolabel policy differs')
    if d['fitting']!={'seeds':[1729,1730,1731],'epochs':1000,'learning_rate':.01,'selection':'lowest_training_loss_only'}:
        raise ValueError('Prespecified real fit policy differs')
    if d['K']!=10 or d['total_calls']!=expected_calls or tuple(d['contexts'])!=CONTEXTS:
        raise ValueError('Research sampling protocol changed')
    if require_frozen and d['status']!='human_reviewed_frozen': raise ValueError('Human review must be frozen before real research calls')
    return True

def freeze_review(design,reviews):
    validate_design(design)
    expected={r['option']['point_id'] for r in design['images']}
    if len(reviews)!=len(expected) or {r['point_id'] for r in reviews}!=expected: raise ValueError('Incomplete/duplicate review')
    for r in reviews:
        if not (r.get('decision')=='accept' and r.get('target_segment')=='visible' and
                r.get('walking_space')=='visible' and r.get('reviewer','').strip()):
            raise ValueError('Every selected image needs explicit accept, visible segment/space, and reviewer')
    out=copy.deepcopy(design); out.pop('design_id')
    out.update(status='human_reviewed_frozen',review_records=sorted(reviews,key=lambda r:r['point_id']),
               candidate_design_id=design['design_id'])
    out['design_id']=digest(out)
    return out
