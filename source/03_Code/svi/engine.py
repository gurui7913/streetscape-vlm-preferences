"""Checkpointed original statistical trajectory. No connectedness or best-of-N gate."""
import copy
import hashlib
import json
import os
import threading
import platform
from contextlib import contextmanager
from pathlib import Path
from svi.protocol import digest,write_json,freeze_run,components,parse
from svi.baseline import (load_baseline,aggregate_primary,graph_restore,graph_dump,pack_utilities,unpack_utilities,agent_response,request_schedule)
from svi.design import validate
from svi.random_state import capture,restore
from svi.prompt_spec import prompt_fingerprint
_PROCESS_RNG_LOCK=threading.RLock()

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def immutable(path,value):
    value=json.loads(json.dumps(value,allow_nan=False));path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read(path)!=value:raise ValueError('Immutable artifact changed: '+str(path))
    else:
        with path.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
    return value

def source_identity():
    code=Path(__file__).resolve().parents[1]
    return {p.relative_to(code).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('svi','compute_utilities','baseline_locked') for p in sorted((code/folder).rglob('*.py'))}

class Experiment:
    def __init__(self,root,design,context,kind='synthetic',model_identity=None,epochs=None):
        validate(design,require_review=kind=='real')
        if context not in design['contexts'] or kind not in ('synthetic','real'):raise ValueError('Invalid context/kind')
        self.root=Path(root).resolve()
        if os.name=='nt' and not str(self.root).startswith('\\\\?\\'):
            self.root=Path('\\\\?\\'+str(self.root))
        self.d=design;self.context=context;self.kind=kind;self.b=load_baseline()
        self.epochs=design['fitting']['epochs'] if epochs is None else epochs
        if kind=='real' and self.epochs!=design['fitting']['epochs']:raise ValueError('Real fit epochs differ from design')
        self.dest=self.root/'05_Runs'/kind/design['version']/context
        import numpy as np,torch,networkx as nx
        profile_version='pilot' if 'streetview-pilot' in design['version'] else 'historical-selected-pairs' if 'historical-selected-pairs' in design['version'] else 'historical-baseline'
        self.identity={'version':profile_version,'design':design,'context':context,'kind':kind,'epochs':self.epochs,
                       'statistical_environment':{'python':platform.python_version(),'numpy':np.__version__,'networkx':nx.__version__,'torch_public_version':str(torch.__version__).split('+')[0]},
                       'model_identity':model_identity or {'model':'synthetic-prestored'},'code':source_identity(),
                       'prompt':prompt_fingerprint(context,'choice_only'),'system_message':'You are a helpful assistant.',
                       'response_order':design['method'].get('request_order','local RoundRunner pair -> original/flipped prompt -> repetition'),
                       'rng_policy':'one checkpointed Python/NumPy/Torch CPU/CUDA trajectory; no fit/request reseeding'}
        self.identity=json.loads(json.dumps(self.identity));self.run_id=digest(self.identity)
        if kind=='real':
            meta=self.identity['model_identity'];protocol=design['protocol']
            if meta.get('model_id')!=protocol['model'] or meta.get('model_revision')!=protocol['revision']:
                raise ValueError('Actual model identity differs from design')
            generation=meta.get('generation_config',{})
            if any(generation.get(key)!=protocol[key] for key in ('temperature','do_sample','max_new_tokens')):
                raise ValueError('Actual generation settings differ from design')
        if (self.dest/'run_manifest.json').exists() and read(self.dest/'run_manifest.json')!=self.identity:
            raise ValueError('Run identity mismatch before any load/write')

    @contextmanager
    def transaction(self):
        with _PROCESS_RNG_LOCK:
            self.dest.mkdir(parents=True,exist_ok=True);path=self.dest/'.writer.lock'
            with path.open('x') as f:f.write(str(os.getpid()))
            outer=capture()
            try:yield
            finally:
                restore(outer);path.unlink()

    def state(self):
        state=read(self.dest/'state.json')
        if state.get('run_id')!=self.run_id or state.get('state_id')!=digest({k:v for k,v in state.items() if k!='state_id'}):
            raise ValueError('State run identity/hash mismatch')
        if state['partition'] not in ('train','holdout') or state['status'] not in ('selected','collected','fitted','finalized'):
            raise ValueError('Invalid phase state')
        pool=set(map(tuple,self.d['split']['train_pool_iteration_order']));hold=set(map(tuple,self.d['split']['holdout']))
        pairs=list(map(tuple,state['pairs']));allowed=pool if state['partition']=='train' else hold
        if len(pairs)!=len(set(pairs)) or not set(pairs)<=allowed:raise ValueError('State pair leakage')
        if any((r['option_A']['id'],r['option_B']['id']) not in pool for r in state['graph']):raise ValueError('State graph contains holdout/unknown edge')
        if state['partition']=='holdout' or state['status']=='finalized':
            saved=read(self.dest/'history/final_fit.json')
            if state['graph']!=saved['graph_after'] or state['utilities']!=saved['utilities']:raise ValueError('State final snapshot differs')
        elif state['status']=='fitted':
            saved=read(self.dest/'history'/f'round_{state["round"]:02}_fit.json')
            if state['graph']!=saved['graph_after'] or state['utilities']!=saved['utilities']:raise ValueError('State fitted snapshot differs')
        elif state['round']>0:
            saved=read(self.dest/'history'/f'round_{state["round"]-1:02}_fit.json')
            if state['graph']!=saved['graph_after'] or state['utilities']!=saved['utilities']:raise ValueError('State previous snapshot differs')
        return state
    def save_rng(self,rng):
        token=digest(rng);immutable(self.dest/'rng_states'/f'{token}.json',rng);return token
    def get_rng(self,token):
        rng=read(self.dest/'rng_states'/f'{token}.json')
        if digest(rng)!=token:raise ValueError('RNG snapshot altered')
        return rng
    def commit(self,state):
        state.pop('state_id',None);state['state_id']=digest(state);write_json(self.dest/'state.json',state)
    def graph(self,state):return graph_restore(self.b,self.d,state['graph'])
    def restore_phase(self,state):
        graph=self.graph(state);restore(self.get_rng(state['rng']));return graph
    def stage_path(self,state):
        label=f'round_{state["round"]:02}' if state['partition']=='train' else 'holdout'
        return self.dest/label

    def initialize(self,launch_rng=None):
        if (self.dest/'state.json').exists():return self.state()
        freeze_run(self.dest,self.identity)
        with self.transaction():
            initial=launch_rng or capture();restore(initial)
            graph=graph_restore(self.b,self.d)
            pairs=graph.sample_regular_graph(self.d['active_learning']['degree'],self.d['active_learning']['seed'])
            target=(self.d['n']*self.d['active_learning']['degree'])//2
            if len(pairs)<target:
                import random
                pool=list(graph.training_edges_pool-set(pairs));pairs.extend(random.sample(pool,min(target-len(pairs),len(pool))))
            if json.loads(json.dumps(pairs))!=self.d['split']['initial_pairs']:raise ValueError('Original initial sampling differs from frozen design/library version')
            if list(map(tuple,self.d['split']['train_pool_iteration_order']))!=list(graph.training_edges_pool):
                raise ValueError('Training pool traversal changed')
            state={'run_id':self.run_id,'round':0,'partition':'train','status':'selected','pairs':pairs,'graph':[],
                   'utilities':None,'rng':self.save_rng(capture()),'fits':0,'launch_rng':self.save_rng(initial)}
            self.commit(state)
            immutable(self.dest/'history/round_00_selection.json',{'pairs':pairs,'rng_after':state['rng'],
                      'components':[len(c) for c in components([o['id'] for o in self.d['options']],pairs)],
                      'repairs':0,'source':'original sample_regular_graph plus original two-level top-up'})
            return state

    def read_rows(self,state):
        path=self.stage_path(state)/'responses.jsonl';rows=[]
        if path.exists():rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        wanted={(a,b,order,k) for a,b in state['pairs'] for order in ('AB','BA') for k in range(self.d['K'])}
        seen=set()
        for row in rows:
            key=(row['a'],row['b'],row['order'],row['rep'])
            if key in seen or key not in wanted or row['run_id']!=self.run_id or row['context']!=self.context:raise ValueError('Response identity/duplicate mismatch')
            self.get_rng(row['rng_after']);seen.add(key)
        return rows,wanted

    def collect(self,agent,max_calls=200,interrupt_after=None):
        if type(max_calls) is not int or not 1<=max_calls<=1000:raise ValueError('max_calls must be1..1000')
        if not (self.dest/'state.json').exists():raise ValueError('Initialize first')
        with self.transaction():
            state=self.state()
            if state['status'] not in ('selected','collected'):raise ValueError('Not a collection phase')
            if state['partition']=='holdout':verify_bundle(self.root,self.d,self.kind)
            self.restore_phase(state);rows,wanted=self.read_rows(state)
            if rows:restore(self.get_rng(rows[-1]['rng_after']))
            done={(r['a'],r['b'],r['order'],r['rep']) for r in rows}
            if self.d['method'].get('request_order')=='official_messages_times_K':
                scheduled=request_schedule(state['pairs'],self.d['K'],self.context)
            else:
                scheduled=[dict(a=a,b=b,order=order,rep=k,context=self.context) for a,b in state['pairs']
                           for order in ('AB','BA') for k in range(self.d['K'])]
            pending=[r for r in scheduled if (r['a'],r['b'],r['order'],r['rep']) not in done]
            new=0;attempts=0;stop=None
            for req in pending[:max_calls]:
                attempts+=1;before=self.save_rng(capture());path=self.stage_path(state)
                path.mkdir(parents=True,exist_ok=True)
                with (path/'attempts.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(request=req,rng_before=before))+'\n');f.flush();os.fsync(f.fileno())
                try:
                    result=agent(req)
                    if not isinstance(result,dict):raise TypeError('Adapter must return raw-result dict')
                    if result.get('error'):raise RuntimeError('Adapter reported operational error: '+str(result['error']))
                    if any(k in result for k in ('a','b','order','rep','run_id','context','rng_after')):raise ValueError('Adapter overwrote request identity')
                except Exception as error:
                    # Original local Qwen propagates generation errors before saving a response.
                    # Do not manufacture a None/half-vote for uncompleted transport/OOM.
                    stop={'type':type(error).__name__,'message':str(error),'rng_before':before}
                    immutable(path/f'failure_{len(list(path.glob("failure_*.json"))):06}.json',stop)
                    restore(self.get_rng(before));break
                row=dict(req,**result,run_id=self.run_id,rng_after=self.save_rng(capture()))
                row['response']=agent_response(self.b,row,self.d['method'].get('response_parser','legacy_qwen'))
                row['strict_diagnostic']=parse(row.get('raw'),row.get('truncated',False),row.get('error'))
                with (path/'responses.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
                rows.append(row);new+=1
                if interrupt_after and new==interrupt_after:
                    # Audit hook simulates crash after durable response and before state commit.
                    raise InterruptedError('CPU audit interruption after durable response')
            state['rng']=rows[-1]['rng_after'] if rows else state['rng']
            complete=len(rows)==len(wanted);state['status']='collected' if complete else 'selected';self.commit(state)
            report={'new_calls':new,'stored_calls':len(rows),'expected_calls':len(wanted),'attempts':attempts,'complete':complete,
                    'context':self.context,'round':state['round'],'partition':state['partition'],'stop':stop}
            write_json(self.stage_path(state)/'collection_status.json',report);return report

    def _fit_once(self,graph):
        import math
        before=self.save_rng(capture())
        u,loss,accuracy=self.b['fit_thurstonian_model'](graph,self.epochs,self.d['fitting']['learning_rate'])
        if not math.isfinite(float(loss)):raise ValueError('Original fitter produced nonfinite loss; preserved input remains uncommitted')
        diag={'components':[len(c) for c in components([o['id'] for o in self.d['options']],list(graph.edges))],
              'disconnected_allowed':True,'variance_range':[min(float(x['variance']) for x in u.values()),max(float(x['variance']) for x in u.values())],
              'epochs':self.epochs,'convergence_not_proven_by_finite_loss':True,'multistart_used':False}
        return {'utilities':pack_utilities(u),'log_loss':float(loss),'accuracy':float(accuracy),'rng_before':before,
                'rng_after':self.save_rng(capture()),'fits_this_stage':1,'diagnostics':diag}

    def fit(self):
        with self.transaction():
            state=self.state()
            if state['partition']!='train' or state['status']!='collected':raise ValueError('Complete training responses before fit')
            graph=self.restore_phase(state);rows,wanted=self.read_rows(state)
            if len(rows)!=len(wanted):raise ValueError('Uncompleted slots cannot enter main aggregation')
            pref,diag=aggregate_primary(self.b,graph,[tuple(p) for p in state['pairs']],rows,self.d['K'],
                                        self.d['method'].get('response_parser','legacy_qwen'));graph.add_edges(pref)
            result=self._fit_once(graph);result.update(preference_data=pref,strict_order_diagnostics=diag,
                                                       pair_order=state['pairs'],graph_after=graph_dump(graph))
            immutable(self.dest/'history'/f'round_{state["round"]:02}_fit.json',result)
            state.update(status='fitted',graph=graph_dump(graph),utilities=result['utilities'],rng=result['rng_after'],fits=state['fits']+1)
            self.commit(state);return result

    def select_next(self):
        with self.transaction():
            state=self.state();policy=self.d['active_learning']
            if state['status']!='fitted' or state['round']>=policy['rounds']:raise ValueError('No next active round')
            graph=self.restore_phase(state);u=unpack_utilities(state['utilities']);existing=set(graph.edges)
            selection_path=self.dest/'history'/f'round_{state["round"]+1:02}_selection.json'
            if selection_path.exists():
                # A completed None-seeded selection must be replayed, not redrawn after a commit interruption.
                saved=read(selection_path)
                if saved.get('run_id')!=self.run_id or saved['source_utilities']!=state['utilities'] or saved['seed']!=policy['seed']:
                    raise ValueError('Saved selection identity differs')
                pairs=list(map(tuple,saved['pairs']));restore(self.get_rng(saved['rng_after']))
            else:
                pairs=self.b['generate_additional_pairs'](u,existing,graph.training_edges_pool,policy['pairs_per_round'],policy['P'],policy['Q'],seed=policy['seed'])
            if not pairs:raise ValueError('Original selector returned no pairs; scheduled early-stop needs explicit handling')
            if len(pairs)!=len(set(pairs)) or len(pairs)>policy['pairs_per_round'] or not set(pairs)<=graph.training_edges_pool or set(pairs)&graph.holdout_edge_indices or set(pairs)&existing:raise ValueError('Selection leakage')
            state.update(round=state['round']+1,status='selected',pairs=pairs,rng=self.save_rng(capture()))
            immutable(self.dest/'history'/f'round_{state["round"]:02}_selection.json',{'pairs':pairs,'seed':policy['seed'],'rng_after':state['rng'],'source_utilities':state['utilities'],'run_id':self.run_id})
            self.commit(state);return state

    def finalize(self):
        with self.transaction():
            state=self.state()
            if state['status']=='finalized':return read(self.dest/'history/final_fit.json')
            if state['status']!='fitted' or state['round']!=self.d['active_learning']['rounds']:raise ValueError('Finish all prescribed rounds')
            graph=self.restore_phase(state);u=unpack_utilities(state['utilities'])
            observed={'utilities':state['utilities'],'graph':copy.deepcopy(state['graph']),'rng':state['rng']}
            existing=set(graph.edges);eligible=list(graph.training_edges_pool)
            labels=self.b['generate_pseudolabels'](u,existing,graph.training_edges_pool,self.d['method']['pseudo_threshold'])
            pseudo=[]
            for (a,z),counts in labels.items():
                if (a,z) in graph.holdout_edge_indices or (a,z) in existing:raise ValueError('Pseudolabel leakage')
                p=counts[a]/(counts[a]+counts[z]);data={'option_A':graph.options_by_id[a],'option_B':graph.options_by_id[z],
                    'probability_A':p,'aux_data':{'is_pseudolabel':True,'count_A':counts[a],'count_B':counts[z],'total_responses':counts[a]+counts[z]}}
                graph.add_edges([data]);pseudo.append(data)
            result=self._fit_once(graph);result.update(pseudolabels=pseudo,pseudo_count=len(pseudo),eligible_unqueried_pairs=eligible,
                         observed_control=observed,graph_after=graph_dump(graph),pseudo_threshold=self.d['method']['pseudo_threshold'])
            immutable(self.dest/'history/final_fit.json',result)
            state.update(status='finalized',utilities=result['utilities'],graph=graph_dump(graph),rng=result['rng_after'],
                         observed_control=observed,fits=state['fits']+1)
            self.commit(state);return result

    def select_holdout(self):
        bundle=verify_bundle(self.root,self.d,self.kind)
        with self.transaction():
            state=self.state()
            if state['status'] in ('selected','collected') and state['partition']=='holdout':return state
            if state['status']!='finalized':raise ValueError('Final fit required before holdout')
            graph=self.restore_phase(state)
            state.update(partition='holdout',status='selected',pairs=list(graph.holdout_edge_indices),frozen_bundle_id=digest(bundle))
            self.commit(state);return state

def bundle_path(root,d,kind):return Path(root)/'06_Analysis'/kind/d['version']/'frozen_bundle.json'

def freeze_all(root,d,kind):
    from svi.random_state import capture,restore
    outer=capture();contexts={};models=set();codes=set()
    try:
        for context in d['contexts']:
            path=Path(root)/'05_Runs'/kind/d['version']/context
            manifest=read(path/'run_manifest.json');state=read(path/'state.json')
            if manifest['design']!=json.loads(json.dumps(d)) or state['status'] not in ('finalized','selected','collected'):
                raise ValueError('All contexts must be finalized')
            final=read(path/'history/final_fit.json')
            if state['utilities']!=final['utilities'] or state['observed_control']!=final['observed_control']:raise ValueError('Final snapshot changed')
            models.add(digest(manifest['model_identity']))
            codes.add(digest(manifest['code']))
            if manifest['context']!=context or state['run_id']!=digest(manifest):raise ValueError('Context/state identity changed')
            contexts[context]={'manifest_hash':digest(manifest),'final_hash':digest(final),'utilities':final['utilities'],
                               'observed_control':final['observed_control'],'fits':state['fits']}
        if len(models)!=1:raise ValueError('Model differs across contexts')
        if len(codes)!=1:raise ValueError('Code differs across contexts')
        bundle={'design_id':d['design_id'],'model_identity_hash':next(iter(models)),'contexts':contexts}
        return immutable(bundle_path(root,d,kind),bundle)
    finally:restore(outer)

def verify_bundle(root,d,kind):
    path=bundle_path(root,d,kind)
    if not path.exists():raise ValueError('Freeze all context parameters before holdout collection')
    return freeze_all(root,d,kind)
