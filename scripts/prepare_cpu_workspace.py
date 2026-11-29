"""Prepare an isolated legacy-layout workspace for the two original CPU studies.
Does not run fitting or inference. Refuses an existing destination.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();w=a.output.resolve()
 if w.exists():raise ValueError('Choose a new empty workspace path')
 if w==ROOT or ROOT.is_relative_to(w):raise ValueError('Workspace cannot contain the release')
 w.mkdir(parents=True)
 shutil.copytree(ROOT/'source',w/'01_experiment')
 for source,dest in [('data/raw','05_results/01_raw_records'),('data/analysis','05_results/02_analysis_exports'),('data/design','05_results/03_protocol')]:shutil.copytree(ROOT/source,w/dest)
 allfiles=[f for folder in [w/'01_experiment',w/'05_results'] for f in folder.rglob('*') if f.is_file()]
 entries=[{'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in allfiles]
 for kind,dirname,script in [('fixed_data','post_audit','run_diagnostics.py'),('random_response','random_response_control','run_control.py')]:
  dest=w/'04_analysis'/dirname;dest.mkdir(parents=True)
  for n in [script,'PROTOCOL.json']:shutil.copy2(ROOT/'controls'/kind/n,dest/n)
  if kind=='fixed_data':(dest/'INPUT_MANIFEST_BEFORE.json').write_text(json.dumps({'files':entries,'protocol_sha256':hashlib.sha256((dest/'PROTOCOL.json').read_bytes()).hexdigest()},indent=2),encoding='utf-8')
  else:
   shutil.copy2(ROOT/'controls/random_response/DESIGN.json',dest/'DESIGN.json');(dest/'INPUT_MANIFEST.json').write_text(json.dumps(entries,indent=2),encoding='utf-8')
 print('Prepared new CPU workspace:',w)
 print('No fits or model calls executed. Run the study scripts only if a new simulation/refit is intended.')
if __name__=='__main__':main()
