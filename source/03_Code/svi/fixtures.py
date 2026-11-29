"""Pre-stored synthetic answers, including difficult wrapper/parser cases."""
import json
import math
from pathlib import Path
from svi.protocol import digest

def build_fixture(d,context='general',purpose_change=False):
    ids=[o['id'] for o in d['options']];index={v:i for i,v in enumerate(ids)};table={}
    for i,a in enumerate(ids):
        for z in ids[i+1:]:
            for order in ('AB','BA'):
                for rep in range(d['K']):
                    ma=index[a]/len(ids)*5;mb=index[z]/len(ids)*5
                    if purpose_change and context=='utilitarian':ma,mb=-ma,-mb
                    if purpose_change and context=='leisure':ma,mb=math.sin(index[a]),math.sin(index[z])
                    p=.5*(1+math.erf((ma-mb)/2));underlying=a if rep<round(p*d['K']) else z
                    shown=a if order=='AB' else z;raw='A' if underlying==shown else 'B'
                    selector=(index[a]*17+index[z]*7+rep+(order=='BA')*5)%37
                    if selector==0:raw='?'
                    elif selector==1:raw='A or B'
                    elif selector==2:raw='Answer: '+raw
                    elif selector==3:raw='I cannot choose.'
                    table[f'{a},{z},{order},{rep}']={'raw':raw,'truncated':selector==4}
    return {'synthetic':True,'context':context,'design_id':d['design_id'],'answers':table,'answer_sha256':digest(table),
            'note':'All possible pairs pre-stored solely for CPU equivalence. Not all are queried by the pilot.'}

class FixtureAgent:
    def __init__(self,fixture):
        self.fixture=fixture
        if digest(fixture['answers'])!=fixture['answer_sha256']:raise ValueError('Fixture altered')
    def __call__(self,req):
        if req['context']!=self.fixture['context']:raise ValueError('Fixture context mismatch')
        return dict(self.fixture['answers'][f'{req["a"]},{req["b"]},{req["order"]},{req["rep"]}'])
