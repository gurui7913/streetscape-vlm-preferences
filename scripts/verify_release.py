"""Verify the complete public release against its SHA-256 manifest."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
def verify(root=ROOT):
 root=Path(root);manifest=json.loads((root/'provenance/RELEASE_SHA256.json').read_text(encoding='utf-8'))
 for row in manifest['files']:
  p=(root/row['path']).resolve()
  if not p.is_relative_to(root.resolve()):raise ValueError('Unsafe manifest path')
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Missing or changed release file: '+row['path'])
 return len(manifest['files'])
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT);a=parser.parse_args()
 print('PASS:',verify(a.root),'release files match their SHA-256 hashes.')
