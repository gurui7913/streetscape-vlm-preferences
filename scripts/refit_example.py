"""CPU refit of one fixed saved graph. This is a new diagnostic, not a replacement main fit."""
from pathlib import Path
import argparse,json,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--context',choices=['general','utilitarian','leisure'],default='general');p.add_argument('--graph',choices=['observed','final'],default='observed');p.add_argument('--seed',type=int,default=11);p.add_argument('--epochs',type=int,choices=[1000,2000],default=1000);p.add_argument('--output',type=Path,default=ROOT/'outputs/refit_example.json');a=p.parse_args()
 import random,numpy as np,torch
 torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 sys.path.insert(0,str(ROOT/'source/03_Code'))
 from svi.baseline import load_baseline,graph_restore,pack_utilities
 b=load_baseline();d=json.loads((ROOT/'data/design/frozen_design.json').read_text(encoding='utf-8'))
 name='round_14_fit.json' if a.graph=='observed' else 'final_fit.json';history=json.loads((ROOT/f'data/raw/{a.context}/history/{name}').read_text(encoding='utf-8'));g=graph_restore(b,d,history['graph_after'])
 u,training_loss,training_accuracy=b['fit_thurstonian_model'](g,num_epochs=a.epochs,learning_rate=.01)
 saved=json.loads((ROOT/'data/analysis/analysis_bootstrap_2000.json').read_text(encoding='utf-8'));test=saved['variants']['final']['evaluations'][f'{a.context}_to_{a.context}']['pairs'];options={o['id']:o for o in d['options']}
 g.add_edges([{'option_A':options[r['a']],'option_B':options[r['b']],'probability_A':r['target_primary_p_a'],'aux_data':{}} for r in test])
 result=b['evaluate_thurstonian_model'](g,u,[tuple(x) for x in d['split']['holdout']]);a.output.parent.mkdir(parents=True,exist_ok=True)
 record={'kind':'new_cpu_fixed_data_refit','context':a.context,'graph':a.graph,'seed':a.seed,'epochs':a.epochs,'training_log_loss':training_loss,'training_accuracy':training_accuracy,'heldout_metrics':result,'utilities':pack_utilities(u),'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__},'warning':'No VLM inference or active selection was repeated. Original main fits are unchanged. Numerical equivalence across hardware/software is not guaranteed.'}
 a.output.write_text(json.dumps(record,indent=2),encoding='utf-8');print('Saved new CPU diagnostic:',a.output)
if __name__=='__main__':main()
