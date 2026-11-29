"""Prepare an empty inference workspace and verify user-supplied image hashes.
No image download, model download or inference is performed by this command.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--image-root',type=Path,required=True,help='An authorized local directory containing the design-relative data/images_forward_only files');a=p.parse_args();out=a.output.resolve()
 if out.exists():raise ValueError('Choose a new empty inference workspace')
 d=json.loads((ROOT/'data/design/frozen_design.json').read_text(encoding='utf-8'));imroot=a.image_root.resolve()
 for r in d['images']:
  f=(imroot/r['option']['image_path_relative']).resolve()
  if not f.is_relative_to(imroot) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Missing or mismatched authorized image: '+str(r['option']['id']))
 shutil.copytree(ROOT/'source',out);pilot=out/'01_Data/pilot';pilot.mkdir(parents=True)
 for name in ['frozen_design.json','candidate_design.json','IMAGE_REVIEW.csv']:shutil.copy2(ROOT/'data/design'/name,pilot/name)
 for r in d['images']:
  rel=r['option']['image_path_relative'];dest=out/'01_Data'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(imroot/rel,dest)
 print('Prepared fresh inference workspace; all 30 authorized image hashes match:',out)
 print('No model loaded. Continue manually in the Colab notebook only if you intend new GPU inference.')
if __name__=='__main__':main()
