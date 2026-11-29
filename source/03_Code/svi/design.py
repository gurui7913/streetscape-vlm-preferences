"""Original shuffled holdout -> random regular graph -> original top-up."""
import copy
import math
import json
from svi.protocol import digest,components
from svi.baseline import load_baseline,graph_restore
from svi.random_state import capture,restore

def make_design(previous,profile='historical_baseline'):
    if profile not in ('historical_baseline','historical_selected_pairs','pilot'):raise ValueError('Unknown profile')
    if profile=='pilot' and len(previous['images'])!=30:raise ValueError('Current aligned pilot is the selected30-image case')
    before=capture()
    try:
        images=copy.deepcopy(previous['images']);n=len(images)
        options=sorted((copy.deepcopy(r['option']) for r in images),key=lambda o:o['id'])
        for o in options:o['description']=str(o['id'])
        d={'version':f'historical-baseline-{n}','status':'candidate_pending_manual_review','images':images,
            'dataset_id':digest(images),'n':n,'options':options,'holdout_fraction':.14 if n==30 else .16,'holdout_seed':42,
            'K':10,'contexts':['general','utilitarian','leisure'],
            'active_learning':{'degree':2,'edge_multiplier':.58,'pairs_per_round':20 if n==30 else 15,'P':10.,'Q':20.,'seed':1729,
                               'seed_policy':'same_self_seed_every_round'},
            'fitting':{'fits_per_stage':1,'epochs':1000,'learning_rate':.01,'rng_policy':'capture external launch state once; restore checkpoint; never reseed each fit'},
            'method':{'unparseable_mode':'distribution','main_aggregation':'original_process_responses',
                      'parse_chain':'locked local Qwen extract_choice -> original forced-choice parser',
                      'scoring':'original evaluator; >=0.5 ties positive; clipped log loss',
                      'pseudolabels':True,'pseudo_threshold':.95},
            'protocol':copy.deepcopy(previous['protocol'])}
        if profile in ('historical_selected_pairs','pilot'):
            # Reserve unqueried training candidates for the final inferred-label screening.
            d.update(version=f'historical-selected-pairs-{n}')
            d['active_learning'].update(seed=None,
                                         seed_policy='official constructor default None, unchanged per round')
            d['method'].update(response_parser='official_raw',parse_chain='raw generated text -> original forced-choice parser',
                               request_order='official_messages_times_K',connectivity_repair=False)
        if profile=='pilot':
            d.update(version=f'streetview-pilot',holdout_fraction=.05,
                     image_selection=copy.deepcopy(previous['selection']))
            d['active_learning']['edge_multiplier']=2.
        b=load_baseline();g=graph_restore(b,d)
        initial=g.sample_regular_graph(degree=2,seed=d['active_learning']['seed'])
        target_initial=(n*2)//2
        if len(initial)<target_initial:
            import random
            remaining=list(g.training_edges_pool-set(initial));initial.extend(random.sample(remaining,min(target_initial-len(initial),len(remaining))))
        target=int(d['active_learning']['edge_multiplier']*n*math.log2(n));rounds=max(0,math.ceil((target-target_initial)/d['active_learning']['pairs_per_round']))
        actual_training=min(len(g.training_edges_pool),len(initial)+rounds*d['active_learning']['pairs_per_round'])
        d['active_learning'].update(target_total_edges=target,rounds=rounds)
        if profile in ('historical_selected_pairs','pilot'):d['active_learning']['queried_training_pairs']=actual_training
        d['split']={'initial_pairs':initial,'holdout':list(g.holdout_edge_indices),'train_pool_iteration_order':list(g.training_edges_pool),
                    'initial_component_sizes':[len(c) for c in components([o['id'] for o in options],initial)]}
        d['total_calls']=(actual_training+len(g.holdout_edge_indices))*20*3
        d['design_id']=digest(d)
        return json.loads(json.dumps(d))
    finally:restore(before)

def validate(d,require_review=False):
    if d.get('design_id')!=digest({k:v for k,v in d.items() if k!='design_id'}):raise ValueError('Design hash mismatch')
    aligned='streetview-pilot' in d['version']
    official='historical-selected-pairs' in d['version'] or aligned
    if not official and 'historical-baseline' not in d['version']:raise ValueError('Supported experiment protocol required')
    if d['K']!=10 or d['fitting']['fits_per_stage']!=1 or d['method']['unparseable_mode']!='distribution':raise ValueError('Baseline contract changed')
    expected={'model':'Qwen/Qwen2.5-VL-7B-Instruct','revision':'cc594898137f460bfe9f0759e9844b3ce807cfb5',
              'temperature':1.,'do_sample':True,'max_new_tokens':10,'reasoning_mode':'choice_only','active_learning':True,'pseudolabels':True}
    if d['protocol']!=expected:raise ValueError('Frozen generation protocol differs from locked adapter')
    ids=[o['id'] for o in d['options']];initial=list(map(tuple,d['split']['initial_pairs']));hold=set(map(tuple,d['split']['holdout']));pool=set(map(tuple,d['split']['train_pool_iteration_order']))
    if d['dataset_id']!=digest(d['images']):raise ValueError('Image version mismatch')
    if ids!=sorted(ids) or len(ids)!=d['n'] or len(set(ids))!=len(ids):raise ValueError('Options order/identity mismatch')
    if len(initial)!=len(set(initial)) or set(initial)&hold or not set(initial)<=pool:raise ValueError('Initial/holdout leakage')
    if pool&hold or len(pool|hold)!=len(ids)*(len(ids)-1)//2:raise ValueError('Split mismatch')
    p=d['active_learning'];rounds=max(0,math.ceil((int(p['edge_multiplier']*len(ids)*math.log2(len(ids)))-(len(ids)*p['degree'])//2)/p['pairs_per_round']))
    actual_training=min(len(pool),len(initial)+rounds*p['pairs_per_round'])
    if rounds!=p['rounds'] or d['total_calls']!=(actual_training+len(hold))*2*d['K']*3:raise ValueError('Actual budget differs')
    if not official and len(pool)-len(initial)-rounds*p['pairs_per_round']<=0:raise ValueError('No unqueried pseudo candidates')
    if official:
        expected_policy={'degree':2,'edge_multiplier':2. if aligned else .58,'pairs_per_round':20 if d['n']==30 else 15,'P':10.,'Q':20.,'seed':None}
        expected_holdout=.05 if aligned else .14 if d['n']==30 else .16
        if any(p[k]!=v for k,v in expected_policy.items()) or d['holdout_fraction']!=expected_holdout or d['holdout_seed']!=42:
            raise ValueError('Selected-pair profile changed')
        if d['method'].get('response_parser')!='official_raw' or d['method'].get('request_order')!='official_messages_times_K' or d['method'].get('connectivity_repair') is not False:
            raise ValueError('Official parser/order/initialization changed')
    if require_review and d['status']!='human_reviewed_frozen':raise ValueError('Human review required before real research')
    if require_review:
        review=d.get('review',[])
        if len(review)!=len(ids) or {r.get('point_id') for r in review}!={r['option']['point_id'] for r in d['images']} or any(r.get('decision')!='accept' or r.get('target_segment')!='visible' or r.get('walking_space')!='visible' or not r.get('reviewer','').strip() for r in review):
            raise ValueError('Actual review records required')
    return True

def freeze_review(d,reviews):
    validate(d);wanted={r['option']['point_id'] for r in d['images']}
    if len(reviews)!=len(wanted) or {r['point_id'] for r in reviews}!=wanted:raise ValueError('Incomplete review')
    if any(r.get('decision')!='accept' or r.get('target_segment')!='visible' or r.get('walking_space')!='visible' or not r.get('reviewer','').strip() for r in reviews):raise ValueError('Explicit image acceptance required')
    result=copy.deepcopy(d);result.pop('design_id');result.update(status='human_reviewed_frozen',candidate_design_id=d['design_id'],review=reviews);result['design_id']=digest(result);return result
