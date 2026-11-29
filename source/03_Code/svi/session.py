"""Named context handles share one underlying VLM and one backend implementation."""
import json
import threading
from pathlib import Path
from svi.engine import Experiment,immutable,freeze_all,read
from svi.protocol import freeze_run,digest
from svi.random_state import capture
from svi.design import validate
from svi.prompt_spec import prompt_fingerprint
_SHARED_MODEL_LOCK=threading.RLock()

class ContextSession:
    def __init__(self,root,design,context,agent,kind='real',epochs=None):
        if context not in design['contexts']:raise ValueError('Unknown context')
        self.root=Path(root);self.design=design;self._context=context;self.agent=agent;self.kind=kind;self.epochs=epochs
    @property
    def context(self):return self._context
    def engine(self):
        metadata=getattr(self.agent,'metadata',{'model':'synthetic-prestored'})
        return Experiment(self.root,self.design,self.context,self.kind,metadata,epochs=self.epochs)
    def initialize(self):
        with _SHARED_MODEL_LOCK:
            e=self.engine();freeze_run(e.dest,e.identity)
            if hasattr(self.agent,'load'):self.agent.load(e.dest,{'effective_model':self.agent.metadata})
            launch=self.root/'05_Runs'/self.kind/self.design['version']/'launch_rng.json'
            if not launch.exists():immutable(launch,capture())
            return e.initialize(read(launch))
    def _expect(self,partition,round_index=None):
        e=self.engine();s=e.state()
        if s['partition']!=partition or (round_index is not None and s['round']!=round_index):
            raise ValueError(f'Context={self.context}: expected {partition}/round{round_index}, actual {s["partition"]}/round{s["round"]}')
        return e
    def _call(self,req):
        if req['context']!=self.context:raise ValueError('Request context mismatch')
        if hasattr(self.agent,'context'):self.agent.context=self.context
        return self.agent(req)
    def collect(self,*,round_index,max_calls=200):
        with _SHARED_MODEL_LOCK:
            e=self._expect('train',round_index)
            if hasattr(self.agent,'load'):self.agent.load(e.dest,{'effective_model':self.agent.metadata})
            return e.collect(self._call,max_calls)
    def fit(self,*,round_index):
        with _SHARED_MODEL_LOCK:return self._expect('train',round_index).fit()
    def next_round(self,*,round_index):
        with _SHARED_MODEL_LOCK:return self._expect('train',round_index-1).select_next()
    def finalize(self):
        with _SHARED_MODEL_LOCK:return self._expect('train',self.design['active_learning']['rounds']).finalize()
    def start_test(self):
        with _SHARED_MODEL_LOCK:return self.engine().select_holdout()
    def collect_test(self,*,max_calls=200):
        with _SHARED_MODEL_LOCK:
            e=self._expect('holdout')
            if hasattr(self.agent,'load'):self.agent.load(e.dest,{'effective_model':self.agent.metadata})
            return e.collect(self._call,max_calls)
    def status(self):
        e=self.engine();s=e.state();rows,wanted=e.read_rows(s)
        return {'context':self.context,'round':s['round'],'partition':s['partition'],'status':s['status'],
                'stored_calls':len(rows),'stage_call_budget':len(wanted),'total_pilot_call_budget':self.design['total_calls'],
                'main_fits_so_far':s['fits'],'run_id':e.run_id}

def technical_smoke(root,d,agent,context,max_calls=4):
    """Hard bounded2pairs x2orders xK1; never calls the research loop."""
    if type(max_calls) is not int or not 1<=max_calls<=4:raise ValueError('Technical smoke cap is4calls per context')
    if context not in d['contexts']:raise ValueError('Unknown smoke context')
    metadata=getattr(agent,'metadata',{'model':'synthetic-prestored'})
    identity={'technical_smoke':True,'context':context,'pairs':d['split']['initial_pairs'][:2],'K':1,
              'model':metadata,'design_id':d['design_id'],'prompt':prompt_fingerprint(context,'choice_only')}
    dest=Path(root)/'05_Runs/technical_smoke'/context;freeze_run(dest,identity)
    if hasattr(agent,'load'):agent.load(dest,{'effective_model':metadata})
    path=dest/'responses.jsonl';rows=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
    existing={(r['a'],r['b'],r['order']) for r in rows};new=0
    for a,z in identity['pairs']:
        for order in ('AB','BA'):
            if (a,z,order) in existing:continue
            if new>=max_calls:return {'context':context,'new_calls':new,'stored_calls':len(rows),'complete':len(rows)==4}
            req=dict(a=a,b=z,order=order,rep=0,context=context)
            if hasattr(agent,'context'):agent.context=context
            result=agent(req);row=dict(req,**result)
            with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            rows.append(row);new+=1
    return {'context':context,'new_calls':new,'stored_calls':len(rows),'complete':len(rows)==4}
