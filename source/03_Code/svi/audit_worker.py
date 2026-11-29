"""Actual separate-process stage worker, used by CPU equivalence tests."""
import argparse,json
from pathlib import Path
from svi.engine import Experiment
from svi.fixtures import FixtureAgent

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--design',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True);p.add_argument('--launch',type=Path,required=True)
    p.add_argument('--action',choices=('init','collect','fit','select','finalize'),required=True)
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--max-calls',type=int,default=1000);p.add_argument('--interrupt-after',type=int)
    a=p.parse_args();d=json.loads(a.design.read_text(encoding='utf8'));fixture=json.loads(a.fixture.read_text(encoding='utf8'))
    e=Experiment(a.root,d,fixture['context'],epochs=a.epochs)
    if a.action=='init':e.initialize(json.loads(a.launch.read_text(encoding='utf8')))
    elif a.action=='collect':e.collect(FixtureAgent(fixture),a.max_calls,interrupt_after=a.interrupt_after)
    elif a.action=='fit':e.fit()
    elif a.action=='select':e.select_next()
    else:e.finalize()

if __name__=='__main__':main()
