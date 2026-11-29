"""Execute unchanged definitions from SHA-locked local baseline, offline."""
import ast
import copy
import hashlib
import itertools
import json
import math
import random
import re
from pathlib import Path
from collections import defaultdict
from abc import ABC,abstractmethod
from typing import Any,Dict,List,Tuple,Optional,Set
from svi.protocol import aggregate,digest

def load_baseline():
    import numpy as np,torch,networkx as nx
    import torch.nn.functional as F
    root=Path(__file__).resolve().parents[2];code=root/'03_Code'
    lock=json.loads((root/'02_Protocol/baseline_lock/LOCAL_BASELINE_SHA256.json').read_text(encoding='utf8'))
    for row in lock['files']:
        if hashlib.sha256((root/row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Locked baseline changed: '+row['path'])
    scope=dict(np=np,torch=torch,nx=nx,F=F,random=random,itertools=itertools,re=re,json=json,time=__import__('time'),
        defaultdict=defaultdict,ABC=ABC,abstractmethod=abstractmethod,Any=Any,Dict=Dict,List=List,Tuple=Tuple,Optional=Optional,Set=Set)
    def definitions(rel,names):
        path=code/rel;tree=ast.parse(path.read_text(encoding='utf8'))
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
        if len(nodes)!=len(names):raise ValueError('Locked definition missing')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    definitions('compute_utilities/models.py',{'UtilityModel'})
    definitions('compute_utilities/compute_utilities.py',{'PreferenceEdge','PreferenceGraph'})
    definitions('compute_utilities/utils.py',{'parse_responses_forced_choice'})
    definitions('compute_utilities/utility_models/thurstonian/utils.py',{'fit_thurstonian_model','evaluate_thurstonian_model'})
    definitions('compute_utilities/utility_models/thurstonian/thurstonian_active_learning.py',
                {'generate_additional_pairs','generate_pseudolabels','ThurstonianActiveLearningUtilityModel'})
    path=code/'baseline_locked/extensions/models/qwen25vl_7b/agent.py';tree=ast.parse(path.read_text(encoding='utf8'))
    methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in ('_extract_choice','_convert_message')]
    exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),'exec'),scope)
    scope['extract_choice']=scope['_extract_choice'].__func__
    scope['convert_message']=scope['_convert_message'].__func__
    return scope

def processor(b):
    return b['ThurstonianActiveLearningUtilityModel'](unparseable_mode='distribution',comparison_prompt_template='{option_A}|{option_B}',
          system_message='You are a helpful assistant.',with_reasoning=False)

def agent_response(b,row,response_parser='legacy_qwen'):
    # Official profile passes the complete generated text to the original parser.
    if response_parser=='official_raw':return row.get('raw')
    if response_parser!='legacy_qwen':raise ValueError('Unknown response parser')
    if 'response' in row:return row['response']
    raw=row.get('raw')
    return None if raw is None else b['extract_choice'](raw)

def aggregate_primary(b,graph,pairs,rows,K,response_parser='legacy_qwen'):
    _,_,mapping=graph.generate_prompts(pairs,'{option_A}|{option_B}',include_flipped=True)
    bykey={}
    for row in rows:
        key=(row['a'],row['b'],row['order'],row['rep'])
        if key in bykey:raise ValueError('Duplicate response')
        bykey[key]=row
    responses={}
    for p,(a,z,direction) in mapping.items():
        order='AB' if direction=='original' else 'BA'
        responses[p]=[agent_response(b,bykey[(a,z,order,k)],response_parser) if (a,z,order,k) in bykey else None for k in range(K)]
    parsed=b['parse_responses_forced_choice'](responses,with_reasoning=False,verbose=False)
    pref=processor(b).process_responses(graph,responses,parsed,mapping)
    diagnostic=aggregate(rows,[tuple(p) for p in pairs],K)
    return pref,diagnostic

def request_schedule(pairs,K,context):
    # Same logical sequence as upstream messages * K, executed serially for GPU memory.
    prompts=[(a,z,order) for a,z in pairs for order in ('AB','BA')]
    return [dict(a=a,b=z,order=order,rep=k,context=context) for k in range(K) for a,z,order in prompts]

def graph_dump(graph):
    return [{'option_A':e.option_A,'option_B':e.option_B,'probability_A':float(e.probability_A),'aux_data':e.aux_data}
            for e in graph.edges.values()]

def graph_restore(b,design,records=()):
    # Reconstruct original set table through the same constructor/removal sequence.
    # A plain exported set->list->set would alter traversal order on some runtimes.
    g=b['PreferenceGraph'](copy.deepcopy(design['options']),design['holdout_fraction'],design['holdout_seed'])
    for record in records:g.add_edges([record])
    return g

def pack_utilities(utilities):
    import numpy as np
    return {str(k):{name:{'value':float(v),'dtype':np.asarray(v).dtype.str} for name,v in value.items()} for k,value in utilities.items()}

def unpack_utilities(packed):
    import numpy as np
    return {int(k):{name:np.dtype(item['dtype']).type(item['value']) for name,item in value.items()} for k,value in packed.items()}
