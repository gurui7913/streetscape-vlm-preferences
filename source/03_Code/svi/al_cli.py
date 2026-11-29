"""Authoritative CLI dispatch for restored baseline. historical entrypoints are archived."""
from pathlib import Path
import hashlib
from svi.cli import main

def verify_images(d,data_root,spot=False):
    from PIL import Image
    base=Path(data_root).resolve();images=d['images']
    selected=[images[i] for i in sorted({0,len(images)//2,len(images)-1})] if spot else images
    for record in selected:
        path=(base/record['option']['image_path_relative']).resolve()
        if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Selected image path/hash mismatch')
        with Image.open(path) as image:image.load()
    return len(selected)

if __name__=='__main__':main()
