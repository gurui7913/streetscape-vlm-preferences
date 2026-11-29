"""Single authoritative CLI for restored baseline stages."""
import argparse,csv,json,shutil
from pathlib import Path
from svi.protocol import write_json,digest
from svi.design import make_design,validate,freeze_review
from svi.engine import Experiment,freeze_all,immutable,read
from svi.fixtures import build_fixture,FixtureAgent
from svi.random_state import capture

def prepare(root,profile='historical_baseline'):
    for n in ((30,) if profile=='pilot' else (30,20)):
        oldpath=root/'01_Data/pilot';old=read(root/f'03_Code/tests/fixtures/sample_{n}.json');d=make_design(old,profile=profile)
        label='pilot' if profile=='pilot' else f'historical_selected_{n}' if profile=='historical_selected_pairs' else f'historical_baseline_{n}'
        dest=root/'01_Data'/label;immutable(dest/'candidate_design.json',d)
        for source in oldpath.glob('CONTACT_SHEET_*.jpg'):
            if not (dest/source.name).exists():shutil.copy2(source,dest/source.name)
        if not (dest/'IMAGE_REVIEW.csv').exists():shutil.copy2(oldpath/'IMAGE_REVIEW.csv',dest/'IMAGE_REVIEW.csv')
        immutable(root/'02_Protocol'/label/'CANDIDATE_PROTOCOL.json',d)
        print(json.dumps({'n':n,'calls':d['total_calls'],'initial_components':d['split']['initial_component_sizes'],'rounds':d['active_learning']['rounds']}))

def main(argv=None):
    p=argparse.ArgumentParser(description='Restored local baseline; one fit/stage, original parser/counts/RNG trajectory')
    p.add_argument('action',choices=('prepare-current','preview','preflight','freeze-review','initialize','collect','fit','next','finalize','freeze-evaluation','test-select','test-collect','analyze','smoke'))
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--design',type=Path)
    p.add_argument('--context',choices=('general','utilitarian','leisure'),default='general');p.add_argument('--round',type=int)
    p.add_argument('--kind',choices=('synthetic','real'),default='synthetic');p.add_argument('--real',action='store_true')
    p.add_argument('--max-calls',type=int,default=200);p.add_argument('--epochs',type=int);p.add_argument('--fixture',type=Path)
    p.add_argument('--review',type=Path);p.add_argument('--frozen-design',type=Path);p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args(argv);root=a.root.resolve()
    if not 1<=a.max_calls<=1000:p.error('max-calls must be1..1000')
    if a.action=='prepare-current':prepare(root,'pilot');return
    if not a.design:p.error('--design required')
    d=read(a.design);validate(d);kind='real' if a.real else a.kind
    if a.action=='preview':
        print(json.dumps({'status':d['status'],'version':d['version'],'images':d['n'],'rounds':d['active_learning']['rounds'],
           'initial_components':d['split']['initial_component_sizes'],'calls':d['total_calls'],'initial_pair_order':d['split']['initial_pairs'],
           'holdout_count':len(d['split']['holdout']),'fit_policy':d['fitting'],'method':d['method']},indent=2));return
    if a.action=='preflight':
        from svi.al_cli import verify_images
        count=verify_images(d,root/'01_Data')
        immutable(a.design.parent/f'PREFLIGHT_{d["design_id"]}.json',{'design_id':d['design_id'],'dataset_id':d['dataset_id'],'images_verified':count})
        print('images verified',count);return
    if a.action=='freeze-review':
        if not a.review or not a.frozen_design:p.error('--review and --frozen-design required')
        with a.review.open(encoding='utf-8-sig',newline='') as f:reviews=list(csv.DictReader(f))
        result=freeze_review(d,reviews);immutable(a.frozen_design,result);print(result['design_id']);return
    if a.action=='freeze-evaluation':freeze_all(root,d,kind);print('frozen before test');return
    if a.action=='analyze':
        from svi.analysis import analyze
        analyze(root,d,kind,a.bootstrap);print('analysis complete');return
    if a.action in ('fit','next','finalize','test-select'):
        manifest=read(root/'05_Runs'/kind/d['version']/a.context/'run_manifest.json')
        e=Experiment(root,d,a.context,kind,model_identity=manifest['model_identity'],epochs=manifest['epochs'])
        state=e.state()
        if a.round is not None and state['round']!=(a.round-1 if a.action=='next' else a.round):raise ValueError('Wrong expected round')
        if a.action=='fit':print(e.fit()['log_loss'])
        elif a.action=='next':print(e.select_next()['round'])
        elif a.action=='finalize':print({'pseudo_count':e.finalize()['pseudo_count']})
        else:e.select_holdout();print('test selected after freeze')
        return
    if kind=='real':
        if a.action!='smoke':validate(d,require_review=True)
        proof=a.design.parent/f'PREFLIGHT_{d["design_id"]}.json'
        if not proof.exists():raise ValueError('Run exact-design CPU preflight first')
        from svi.inference import StreetViewModel
        agent=StreetViewModel(d['options'],root/'01_Data',a.context)
        from svi.session import ContextSession,technical_smoke
        if a.action=='smoke':print(technical_smoke(root,d,agent,a.context,min(a.max_calls,4)));return
        session=ContextSession(root,d,a.context,agent,'real',epochs=a.epochs)
        if a.action=='initialize':session.initialize();print(session.status());return
        # Context and stage checks happen before any model weights load.
        e=session.engine()
        state=e.state()
        if a.round is not None and state['round']!=(a.round-1 if a.action=='next' else a.round):raise ValueError('Wrong expected round')
        if a.action in ('collect','test-collect'):
            if (a.action=='collect')!=(state['partition']=='train'):raise ValueError('Wrong collection partition')
            from svi.protocol import freeze_run
            freeze_run(e.dest,e.identity);agent.load(e.dest,{'effective_model':agent.metadata})
    else:
        fixture=read(a.fixture) if a.fixture else build_fixture(d,a.context)
        agent=FixtureAgent(fixture);e=Experiment(root,d,a.context,kind,epochs=a.epochs)
        if a.action=='smoke':
            from svi.session import technical_smoke
            print(technical_smoke(root,d,agent,a.context,min(a.max_calls,4)));return
        if a.action=='initialize':e.initialize(capture());print('initialized synthetic');return
        state=e.state()
        if a.round is not None and state['round']!=(a.round-1 if a.action=='next' else a.round):raise ValueError('Wrong expected round')
    if a.action in ('collect','test-collect'):
        if (a.action=='collect')!=(e.state()['partition']=='train'):raise ValueError('Wrong collection partition')
        print(e.collect(agent,a.max_calls))
    elif a.action=='fit':
        f=e.fit();print({'loss':f['log_loss'],'fits_this_stage':1,'diagnostics':f['diagnostics']})
    elif a.action=='next':print(e.select_next()['round'])
    elif a.action=='finalize':print({'pseudo_count':e.finalize()['pseudo_count']})
    elif a.action=='test-select':e.select_holdout();print('test selected after freeze')
    else:raise ValueError('Unsupported action in this mode')

if __name__=='__main__':main()
