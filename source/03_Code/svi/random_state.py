"""JSON RNG snapshots; no per-fit/per-request reseeding."""
import base64
import random
import numpy as np
import torch
from svi.protocol import digest
_OPAQUE_CUDA=[]

def _encode(array):return base64.b64encode(array.tobytes()).decode('ascii')

def capture():
    py=random.getstate();n=np.random.get_state()
    return {'python':{'version':py[0],'state':_encode(np.asarray(py[1],dtype=np.uint64)),'gauss':py[2]},
            'numpy':{'kind':n[0],'keys':_encode(n[1].astype(np.uint32)),'pos':int(n[2]),'has_gauss':int(n[3]),'gauss':float(n[4])},
            'torch_cpu':_encode(torch.get_rng_state().numpy()),
            'torch_cuda':[_encode(v.cpu().numpy()) for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else list(_OPAQUE_CUDA),
            'versions':{'numpy':np.__version__,'torch':str(torch.__version__)}}

def restore(state):
    global _OPAQUE_CUDA
    version=state.get('versions',{})
    if version.get('numpy')!=np.__version__ or version.get('torch','').split('+')[0]!=str(torch.__version__).split('+')[0]:
        raise ValueError('RNG/statistical dependency versions differ; do not silently resume across versions')
    p=state['python'];n=state['numpy']
    random.setstate((p['version'],tuple(int(v) for v in np.frombuffer(base64.b64decode(p['state']),dtype=np.uint64)),p['gauss']))
    np.random.set_state((n['kind'],np.frombuffer(base64.b64decode(n['keys']),dtype=np.uint32).copy(),n['pos'],n['has_gauss'],n['gauss']))
    torch.set_rng_state(torch.tensor(list(base64.b64decode(state['torch_cpu'])),dtype=torch.uint8))
    cuda=state.get('torch_cuda',[])
    _OPAQUE_CUDA=list(cuda)
    if cuda:
        if not torch.cuda.is_available():return # CPU fitting carries unmodified CUDA bytes to its next checkpoint.
        if len(cuda)!=torch.cuda.device_count():raise ValueError('CUDA RNG device count changed')
        torch.cuda.set_rng_state_all([torch.tensor(list(base64.b64decode(s)),dtype=torch.uint8) for s in cuda])

def fingerprint(state):return digest(state)
