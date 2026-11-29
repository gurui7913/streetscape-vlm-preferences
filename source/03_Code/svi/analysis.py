"""Baseline scoring, followed by separately named cross-context diagnostics."""
import copy
import json
import math
from pathlib import Path
from svi.baseline import load_baseline,graph_restore,unpack_utilities,aggregate_primary
from svi.engine import Experiment,read,immutable,verify_bundle,bundle_path
from svi.random_state import capture,restore
from svi.protocol import digest
from svi.research_analysis import paired_compare
from svi.research_fit import ranks,spearman

def score(b,graph,utilities,preference_data,pairs):
    import numpy as np,torch
    evaluation=copy.deepcopy(graph);evaluation.add_edges(preference_data)
    baseline=b['evaluate_thurstonian_model'](evaluation,utilities,[tuple(p) for p in pairs])
    records=[]
    # Preserve pair order and the baseline NumPy/Torch dtype path.
    valid=[tuple(p) for p in pairs if tuple(p) in evaluation.edges]
    mu_a=np.array([utilities[a]['mean'] for a,z in valid]);mu_b=np.array([utilities[z]['mean'] for a,z in valid])
    va=np.array([utilities[a]['variance'] for a,z in valid]);vb=np.array([utilities[z]['variance'] for a,z in valid])
    q=torch.distributions.Normal(0,1).cdf(torch.tensor((mu_a-mu_b)/np.sqrt(va+vb+1e-5))).numpy()
    q=np.clip(q,1e-5,1-1e-5)
    truth=np.array([evaluation.edges[pair].probability_A for pair in valid])
    losses=-truth*np.log(q)-(1-truth)*np.log(1-q)
    for (a,z),pred,loss in zip(valid,q,losses):
        edge=evaluation.edges[(a,z)];p=edge.probability_A
        records.append({'a':a,'b':z,'target_primary_p_a':float(p),'predicted_p_a':float(pred),
            'log_loss':float(loss),
            'direction_correct':bool((pred>=.5)==(p>=.5)),
            'computed_target_tie':p==.5,'prediction_tie':bool(pred==.5),
            'diagnostic_direction_excluding_ties':None if p==.5 or pred==.5 else bool((pred>.5)==(p>.5)),
            'count_A':edge.aux_data.get('count_A'),'count_B':edge.aux_data.get('count_B'),
            'effective_count_including_distribution_imputations':edge.aux_data.get('total_responses')})
    return {'baseline_metrics':baseline,'pairs':records,'main_tie_rule':'original >=0.5 for both predictions and labels',
            'main_unparseable_rule':'distribution half-votes are computational imputations, not observed indifference'}

def load_experiment(root,d,context,kind):
    manifest=read(Path(root)/'05_Runs'/kind/d['version']/context/'run_manifest.json')
    return Experiment(root,d,context,kind,model_identity=manifest['model_identity'],epochs=manifest['epochs'])

def evaluate_mode(root,d,kind,source_context,target_context,variant='final',mode='within_context'):
    if mode=='within_context' and source_context!=target_context:raise ValueError('Within-context guard remains active')
    if mode=='cross_context' and (source_context!='general' or target_context not in ('utilitarian','leisure')):raise ValueError('Unprescribed cross-context mode')
    if mode not in ('within_context','cross_context') or variant not in ('final','observed'):raise ValueError('Explicit valid mode/variant required')
    outer=capture()
    try:
        frozen=verify_bundle(root,d,kind);before=digest(frozen);b=load_baseline()
        target=load_experiment(root,d,target_context,kind);state=target.state()
        if state['partition']!='holdout' or state['status']!='collected':raise ValueError('Complete shared direct holdout queries')
        rows,wanted=target.read_rows(state)
        if len(rows)!=len(wanted):raise ValueError('Incomplete test records')
        g=graph_restore(b,d,state['graph']);pref,diagnostics=aggregate_primary(b,g,[tuple(p) for p in state['pairs']],rows,d['K'],
                                                                         d['method'].get('response_parser','legacy_qwen'))
        entry=frozen['contexts'][source_context]
        packed=entry['utilities'] if variant=='final' else entry['observed_control']['utilities']
        result=score(b,g,unpack_utilities(packed),pref,state['pairs'])
        result.update(source_context=source_context,target_context=target_context,mode=mode,variant=variant,
            dataset_id=d['dataset_id'],split_id=d['design_id'],source_parameter_hash=digest(packed),
            source_prompt=frozen['contexts'][source_context]['manifest_hash'],
            target_manifest_hash=digest(target.identity),strict_order_diagnostics=diagnostics,
            log_loss=result['baseline_metrics']['log_loss'],accuracy=result['baseline_metrics']['accuracy'])
        if digest(verify_bundle(root,d,kind))!=before:raise ValueError('Frozen parameters changed during evaluation')
        return result
    finally:restore(outer)

def analyze(root,d,kind,bootstrap=2000):
    bundle=verify_bundle(root,d,kind);variants={}
    for variant in ('observed','final'):
        evaluations={}
        for source,target in [('general','general'),('utilitarian','utilitarian'),('leisure','leisure'),('general','utilitarian'),('general','leisure')]:
            evaluations[f'{source}_to_{target}']=evaluate_mode(root,d,kind,source,target,variant,
                'within_context' if source==target else 'cross_context')
        rr={c:ranks(unpack_utilities(bundle['contexts'][c]['utilities'] if variant=='final' else bundle['contexts'][c]['observed_control']['utilities'])) for c in d['contexts']}
        variants[variant]={'evaluations':evaluations,'paired_transfer':{c:paired_compare(evaluations[f'general_to_{c}'],evaluations[f'{c}_to_{c}'],bootstrap=bootstrap) for c in ('utilitarian','leisure')},
                           'rank_spearman_with_general':{c:spearman(rr['general'],rr[c]) for c in ('utilitarian','leisure')},'ranks':rr}
    effect={c:paired_compare(variants['final']['evaluations'][f'{c}_to_{c}'],variants['observed']['evaluations'][f'{c}_to_{c}'],bootstrap=bootstrap) for c in d['contexts']}
    result={'design_id':d['design_id'],'kind':kind,'variants':variants,'final_refit_vs_last_observed':effect,
            'interpretation':'Final-vs-observed also includes a fresh original fit initialization; not a pure causal pseudolabel effect. No source parameters recalibrated on target.',
            'bootstrap_limits':'Conditional paired descriptive intervals; fixed shared images/fits, not independent-image population confidence intervals.'}
    return immutable(Path(root)/'06_Analysis'/kind/d['version']/f'analysis_bootstrap_{bootstrap}.json',result)
