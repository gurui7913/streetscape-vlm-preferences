"""Recompute the paper's descriptive results without a model or third-party packages.
Original parser functions are loaded from the archived executed source using AST.
"""
from pathlib import Path
from collections import defaultdict
import argparse,ast,csv,hashlib,json,math,random,re,sys
ROOT=Path(__file__).resolve().parents[1]
CONTEXTS=('general','utilitarian','leisure')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def ensure(ok,message):
 if not ok:raise ValueError(message)
def near(a,b,tol=1e-6):ensure(abs(a-b)<=tol,f'Numeric mismatch: {a!r} vs {b!r}; tolerance {tol}')
def forced_choice_parser(root=ROOT):
 path=root/'source/03_Code/compute_utilities/utils.py'
 tree=ast.parse(path.read_text(encoding='utf-8'))
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_responses_forced_choice')
 env={'re':re};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
 return env['parse_responses_forced_choice']
def pooled_counts(rows,parser):
 parsed=parser({0:[r.get('raw') for r in rows]},with_reasoning=False,verbose=False)[0]
 a=b=0.;unparseable=0
 for r,label in zip(rows,parsed):
  if label not in ('A','B'):a+=.5;b+=.5;unparseable+=1
  elif label==('A' if r['order']=='AB' else 'B'):a+=1
  else:b+=1
 return a,b,unparseable
def strict_order(rows):
 answer=[r['raw'].strip() for r in rows if not r.get('truncated',False) and not r.get('error') and isinstance(r.get('raw'),str) and r['raw'].strip() in ('A','B')]
 ensure(answer,'No strict-valid choices for an order')
 # Each caller supplies a single presentation order.
 a=sum(v==('A' if rows[0]['order']=='AB' else 'B') for v in answer)
 return a/len(answer)
def probability(utilities,a,b):
 def get(i,key):
  x=utilities[str(i)][key];return x['value'] if isinstance(x,dict) else x
 delta=get(a,'mean')-get(b,'mean');variance=get(a,'variance')+get(b,'variance')+1e-5
 ensure(variance>0,'Invalid utility variance');q=.5*math.erfc(-delta/math.sqrt(variance*2))
 return min(1-1e-5,max(1e-5,q))
def logloss(y,q):return -y*math.log(q)-(1-y)*math.log(1-q)
def bootstrap(differences,n=2000,seed=42):
 rng=random.Random(seed);draws=sorted(sum(rng.choices(differences,k=len(differences)))/len(differences) for _ in range(n))
 return [draws[int(.025*(n-1))],draws[int(.975*(n-1))]]
def rank(utilities):return {k:i+1 for i,k in enumerate(sorted(utilities,key=lambda k:(-utilities[k]['mean']['value'],int(k))))}
def spearman(left,right):
 ensure(left.keys()==right.keys(),'Rank identities differ');n=len(left)
 return 1-6*sum((left[k]-right[k])**2 for k in left)/(n*(n*n-1))
def audit(root=ROOT):
 root=Path(root);design=read(root/'data/design/frozen_design.json');analysis=read(root/'data/analysis/analysis_bootstrap_2000.json');parser=forced_choice_parser(root)
 ids={x['id'] for x in design['options']};ensure(len(ids)==30,'Expected 30 image identities')
 hold={tuple(p) for p in design['split']['holdout']};initial={tuple(p) for p in design['split']['initial_pairs']}
 ensure(len(hold)==21 and len(initial)==30 and not hold&initial,'Invalid shared split')
 ensure(design['method']['response_parser']=='official_raw','Wrong primary parser profile')
 bundle=read(root/'data/analysis/frozen_bundle.json');summary={};per_pair=[];total=invalid=non_strict=0;raw_hold={}
 for ctx in CONTEXTS:
  folder=root/'data/raw'/ctx;alltrain={};stage_counts=[];context_total=0;context_unparseable=0
  for stage in range(15):
   name=f'round_{stage:02}';rows=lines(folder/name/'responses.jsonl');wanted=30 if stage==0 else 20
   ensure(len(rows)==wanted*20,f'{ctx}/{name}: wrong response count')
   keys={(r['a'],r['b'],r['order'],r['rep']) for r in rows};ensure(len(keys)==len(rows),'Duplicate completed response key')
   selection=read(folder/'history'/f'{name}_selection.json');pairs={tuple(p) for p in selection['pairs']}
   ensure(len(pairs)==wanted and not pairs&hold and not pairs&alltrain.keys(),f'{ctx}: leaked/repeated selected pair')
   if stage==0:ensure(pairs==initial,'Initial pair identities differ across contexts')
   stagegroup=defaultdict(list)
   for r in rows:
    ensure(r['context']==ctx and (r['a'],r['b']) in pairs and r['order'] in ('AB','BA') and 0<=r['rep']<10,'Unexpected raw identity')
    ensure(not r.get('truncated',False),'Truncated response');stagegroup[(r['a'],r['b'])].append(r)
    non_strict+=r['raw'].strip() not in ('A','B')
   for pair,rr in stagegroup.items():
    ensure(len(rr)==20,'Incomplete pair');a,b,u=pooled_counts(rr,parser);alltrain[pair]=(a,b,rr);context_unparseable+=u
   fit=read(folder/'history'/f'{name}_fit.json');ensure(len(fit['graph_after'])==30+stage*20,'Unexpected cumulative graph size')
   ensure(len({(e['option_A']['id'],e['option_B']['id']) for e in fit['graph_after']})==len(alltrain),'Repeated/missing cumulative graph edge')
   for edge in fit['graph_after']:
    pair=(edge['option_A']['id'],edge['option_B']['id']);a,b,_=alltrain[pair];near(edge['probability_A'],a/(a+b),1e-12)
    near(edge['aux_data']['count_A'],a,1e-12);near(edge['aux_data']['count_B'],b,1e-12)
   context_total+=len(rows);stage_counts.append(wanted)
  ensure(len(alltrain)==310,'Expected 310 queried pairs')
  final=read(folder/'history/final_fit.json');pseudo=final['pseudolabels'];expected={'general':60,'utilitarian':58,'leisure':62}[ctx]
  ensure(len(pseudo)==final['pseudo_count']==expected,'Unexpected pseudolabel count');ensure(len(final['eligible_unqueried_pairs'])==104,'Expected 104 remaining candidates')
  ensure(len(final['graph_after'])==310+expected,'Final graph did not retain observed pairs')
  pseudo_pairs=set()
  for edge in pseudo:
   pair=(edge['option_A']['id'],edge['option_B']['id']);ensure(pair not in hold and pair not in alltrain,'Pseudo/test/observed overlap')
   ensure(edge['probability_A'] in (0,1),'Pseudolabel is not a hard label');q=probability(final['observed_control']['utilities'],*pair)
   ensure(max(q,1-q)>=.95-1e-6,'Pseudolabel below threshold');ensure(edge['probability_A']==int(q>=.5),'Reversed inferred-label direction');pseudo_pairs.add(pair)
  expected_final={pair:a/(a+b) for pair,(a,b,rr) in alltrain.items()}
  expected_final.update({(e['option_A']['id'],e['option_B']['id']):e['probability_A'] for e in pseudo})
  ensure(all(isinstance(e,dict) and 'option_A' in e and 'option_B' in e and 'probability_A' in e for e in final['graph_after']),'Malformed final graph edge')
  actual_final={(e['option_A']['id'],e['option_B']['id']):e['probability_A'] for e in final['graph_after']}
  ensure(len(actual_final)==len(final['graph_after']) and actual_final.keys()==expected_final.keys(),'Final graph does not retain observed plus inferred edge identities')
  for pair,y in expected_final.items():near(actual_final[pair],y,1e-12)
  rows=lines(folder/'holdout/responses.jsonl');ensure(len(rows)==420,'Expected 420 held-out responses');ensure(len({(r['a'],r['b'],r['order'],r['rep']) for r in rows})==420,'Duplicate held-out key')
  groups=defaultdict(list)
  for r in rows:ensure((r['a'],r['b']) in hold and r['context']==ctx,'Wrong holdout identity');groups[(r['a'],r['b'])].append(r)
  ensure(set(groups)==hold,'Missing shared holdout pair');raw_hold[ctx]={};major=[];gaps=[];reversals=0
  for pair,rr in groups.items():
   ensure({(r['order'],r['rep']) for r in rr}=={(o,k) for o in ('AB','BA') for k in range(10)},'Incomplete AB/BA repetitions')
   a,b,u=pooled_counts(rr,parser);context_unparseable+=u;raw_hold[ctx][pair]=a/(a+b)
   ab=strict_order([r for r in rr if r['order']=='AB']);ba=strict_order([r for r in rr if r['order']=='BA'])
   major.extend([max(ab,1-ab),max(ba,1-ba)]);gaps.append(abs(ab-ba));reversals+=(ab-.5)*(ba-.5)<0
   for r in rr:non_strict+=r['raw'].strip() not in ('A','B')
  context_total+=len(rows);total+=context_total;invalid+=context_unparseable
  ensure(context_total==6620,'Expected 6620 real responses per context')
  saved=analysis['variants']['final']['evaluations'][f'{ctx}_to_{ctx}'];correct=ties=correct_no_tie=0
  for row in saved['pairs']:
   pair=(row['a'],row['b']);y=raw_hold[ctx][pair];near(y,row['target_primary_p_a'],1e-12)
   q_math=probability(final['utilities'],*pair);near(q_math,row['predicted_p_a']);q=row['predicted_p_a'];near(logloss(y,q),row['log_loss'])
   ok=(q>=.5)==(y>=.5);correct+=ok;ties+=y==.5;correct_no_tie+=ok and y!=.5
   ensure(ok==row['direction_correct'],'Direction scoring differs');per_pair.append(dict(context=ctx,a=pair[0],b=pair[1],observed=y,predicted=q,log_loss=logloss(y,q),observed_tie=y==.5))
  ensure(ties==1 and raw_hold[ctx][(196,298)]==.5,'Unexpected observed tie')
  summary[ctx]={'real_responses':context_total,'queried_pairs':310,'heldout_pairs':21,'remaining_candidates':104,'inferred_pairs':expected,'majority_choice_share_pct':100*sum(major)/len(major),'mean_absolute_order_difference_pp':100*sum(gaps)/21,'strict_reversals':reversals,'direction_correct':correct,'direction_denominator':21,'direction_correct_excluding_ties':correct_no_tie,'non_tied_denominator':20,'observed_ties':ties,'log_loss':sum(r['log_loss'] for r in saved['pairs'])/21}
  near(summary[ctx]['log_loss'],saved['baseline_metrics']['log_loss'])
 ensure(total==19860 and invalid==5 and non_strict==7,'Raw response completeness/parser counts differ')
 # Validate frozen parameters across the stored bundle and the final history files.
 for ctx in CONTEXTS:
  ensure(bundle['contexts'][ctx]['utilities']==read(root/f'data/raw/{ctx}/history/final_fit.json')['utilities'],'Frozen parameter mismatch')
 # Recalculate all within-context/transfer scores, not just the convenient comparisons.
 for variant,data in analysis['variants'].items():
  for comparison,ev in data['evaluations'].items():
   source,target=comparison.split('_to_');record=read(root/f'data/raw/{source}/history/final_fit.json');u=record['utilities'] if variant=='final' else record['observed_control']['utilities']
   for row in ev['pairs']:
    y=raw_hold[target][(row['a'],row['b'])];near(y,row['target_primary_p_a'],1e-12);q=probability(u,row['a'],row['b']);near(q,row['predicted_p_a']);near(logloss(y,row['predicted_p_a']),row['log_loss'])
  for target,pc in data['paired_transfer'].items():
   left=data['evaluations'][f'general_to_{target}']['pairs'];right=data['evaluations'][f'{target}_to_{target}']['pairs'];li={(r['a'],r['b']):r for r in left};ri={(r['a'],r['b']):r for r in right}
   differences=[li[p]['log_loss']-ri[p]['log_loss'] for p in sorted(hold)];near(sum(differences)/21,pc['mean_log_loss_difference_source_minus_target'],1e-12)
   for x,y in zip(bootstrap(differences),pc['paired_bootstrap_percentile_interval']):near(x,y,1e-12)
 for ctx,pc in analysis['final_refit_vs_last_observed'].items():
  left=analysis['variants']['final']['evaluations'][f'{ctx}_to_{ctx}']['pairs'];right=analysis['variants']['observed']['evaluations'][f'{ctx}_to_{ctx}']['pairs'];li={(r['a'],r['b']):r for r in left};ri={(r['a'],r['b']):r for r in right};differences=[li[p]['log_loss']-ri[p]['log_loss'] for p in sorted(hold)]
  for x,y in zip(bootstrap(differences),pc['paired_bootstrap_percentile_interval']):near(x,y,1e-12)
 ranks={ctx:rank(bundle['contexts'][ctx]['utilities']) for ctx in CONTEXTS}
 correlations={f'{a}_to_{b}':spearman(ranks[a],ranks[b]) for a,b in [('general','utilitarian'),('general','leisure'),('utilitarian','leisure')]}
 for ctx in CONTEXTS:
  row=summary[ctx];row.update(spearman_with_general=None,transfer_logloss_difference=None,transfer_interval_low=None,transfer_interval_high=None,transferred_direction_correct=None,mean_absolute_choice_difference_from_general_pp=None)
  if ctx!='general':
   pc=analysis['variants']['final']['paired_transfer'][ctx];row['spearman_with_general']=correlations['general_to_'+ctx];near(row['spearman_with_general'],analysis['variants']['final']['rank_spearman_with_general'][ctx],1e-12)
   row['transfer_logloss_difference']=pc['mean_log_loss_difference_source_minus_target'];row['transfer_interval_low'],row['transfer_interval_high']=pc['paired_bootstrap_percentile_interval'];row['transferred_direction_correct']=sum(x['direction_correct'] for x in analysis['variants']['final']['evaluations'][f'general_to_{ctx}']['pairs'])
   row['mean_absolute_choice_difference_from_general_pp']=100*sum(abs(raw_hold[ctx][p]-raw_hold['general'][p]) for p in hold)/21
   ensure(not any((raw_hold[ctx][p]-.5)*(raw_hold['general'][p]-.5)<0 for p in hold),'Unexpected cross-context strict reversal')
 # Independent synthetic controls: their own labels, never real labels.
 controls=[]
 for k in range(1,11):
  folder=root/f'controls/random_response/replicate_{k:02}';rr=lines(folder/'RANDOM_RESPONSES.jsonl');ensure(len(rr)==6620,'Synthetic response count differs')
  ensure(len({(r['partition'],r['round'],r['a'],r['b'],r['order'],r['rep']) for r in rr})==6620,'Duplicate synthetic response')
  holdrows=defaultdict(list)
  for row in rr:
   ensure(row['raw'] in ('A','B'),'Invalid fair-coin response')
   if row['partition']=='holdout':holdrows[(row['a'],row['b'])].append(row)
  ensure(set(holdrows)==hold,'Random control missing shared holdout')
  trainrows=defaultdict(list)
  for row in rr:
   if row['partition']=='train':trainrows[(row['a'],row['b'])].append(row)
  ensure(len(trainrows)==310 and not set(trainrows)&hold,'Random-control training/test overlap')
  traintruth={pair:pooled_counts(rows,parser) for pair,rows in trainrows.items()}
  for stage in range(16):
   fit=read(folder/f'fit_{stage:02}.json');edges=fit['graph'];expected_count=30+20*min(stage,14)
   ensure(len(edges)==expected_count,'Random-control fit graph size')
   pairs={(e['option_A']['id'],e['option_B']['id']) for e in edges};ensure(len(pairs)==expected_count and not pairs&hold,'Random-control graph leak/duplicate')
   for e in edges:
    pair=(e['option_A']['id'],e['option_B']['id']);aa,bb,_=traintruth[pair];near(e['probability_A'],aa/(aa+bb),1e-12)
  saved=read(folder/'HELDOUT_PREDICTIONS.json');u=read(folder/'FROZEN_UTILITIES.json');ensure(u==read(folder/'fit_15.json')['utilities'],'Random-control frozen parameters differ');losses=[];correct=0
  for row in saved:
   a,b,n=pooled_counts(holdrows[(row['a'],row['b'])],parser);y=a/(a+b);near(y,row['observed'],1e-12);q=probability(u,row['a'],row['b']);near(q,min(1-1e-5,max(1e-5,row['predicted'])));q=min(1-1e-5,max(1e-5,row['predicted']));losses.append(logloss(y,q));correct+=(q>=.5)==(y>=.5)
  result=read(folder/'RESULT.json');near(sum(losses)/21,result['log_loss'],2e-6);near(correct/21,result['accuracy'],1e-12);controls.append(result)
 control_summary=read(root/'controls/random_response/SUMMARY.json')
 for metric in ['accuracy','log_loss']:
  near(sum(r[metric] for r in controls)/10,control_summary[metric]['mean'],1e-12)
 # Check the complete set of 60 saved fixed-data fits, not a selected example.
 with (root/'controls/fixed_data/FIT_SUMMARY.csv').open(encoding='utf-8-sig') as stream:fitrows=list(csv.DictReader(stream))
 fits=read(root/'controls/fixed_data/ALL_FITTED_UTILITIES.json');ensure(len(fitrows)==len(fits)==60,'Expected all 60 CPU fits')
 lookup={(r['context'],r['graph'],int(r['seed']),int(r['epochs'])):r for r in fitrows};ensure(len(lookup)==60,'Duplicate sensitivity fit')
 for fit in fits:
  key=(fit['context'],fit['graph'],fit['seed'],fit['epochs']);r=lookup[key];ensure(set(map(int,fit['utilities']))==ids,'Fixed-data utility identity set differs');truth=analysis['variants']['final']['evaluations'][f'{fit["context"]}_to_{fit["context"]}']['pairs'];ys=[x['target_primary_p_a'] for x in truth];qs=fit['heldout_predictions']
  ensure(len(qs)==21,'Fixed-data prediction count differs')
  for test,q in zip(truth,qs):near(probability(fit['utilities'],test['a'],test['b']),q)
  near(sum(logloss(y,q) for y,q in zip(ys,qs))/21,float(r['log_loss']))
 return {'status':'passed','real_response_count':total,'primary_unparseable':invalid,'non_strict_raw_outputs':non_strict,'contexts':summary,'rank_correlations':correlations,'transfer':analysis['variants']['final']['paired_transfer'],'final_refit':analysis['final_refit_vs_last_observed'],'random_control_mean':{k:control_summary[k]['mean'] for k in ['accuracy','log_loss']},'synthetic_control_runs_checked':10,'random_control_fit_records_checked':160,'synthetic_responses_checked':66200,'fixed_data_fits_checked':60,'probability_tolerance':1e-6,'bootstrap_interval_tolerance':1e-12,'scope':'Saved-data audit and result reproduction; no new VLM inference or statistical refitting'},per_pair

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/review');args=p.parse_args();report,pairs=audit();args.output.mkdir(parents=True,exist_ok=True)
 (args.output/'audit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 fields=list(next(iter(report['contexts'].values())).keys())
 with (args.output/'table2.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['context']+fields);w.writeheader();w.writerows(dict(context=c,**r) for c,r in report['contexts'].items())
 with (args.output/'heldout_recomputed.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
 print('PASS: 19,860 real responses, 10 independent random controls, and 60 saved fixed-data fits checked.')
 print('Results written to',args.output)
if __name__=='__main__':main()





