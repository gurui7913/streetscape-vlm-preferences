"""Real adapter. Instantiation is explicit and only supported inside Colab GPU.

Reference: https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl
The adapter returns raw output; it never guesses an A/B choice.
"""
from __future__ import annotations
import importlib.metadata
import json
import platform
from pathlib import Path
from svi.prompt_spec import build_user_content
from svi.model_constants import SYSTEM
from svi.protocol import digest, write_json

MODEL='Qwen/Qwen2.5-VL-7B-Instruct'
REVISION='cc594898137f460bfe9f0759e9844b3ce807cfb5'

class QwenAdapter:
    def __init__(self,options,data_root,context):
        # Fail before from_pretrained on a local machine.
        import google.colab  # noqa: F401
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU before real inference')
        from transformers import AutoProcessor, GenerationConfig
        self.options={o['id']:o for o in options}; self.root=Path(data_root); self.context=context
        self.processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION)
        self.generation=GenerationConfig.from_pretrained(MODEL,revision=REVISION)
        self.generation.update(max_new_tokens=10,do_sample=True,temperature=1.0,
                               return_dict_in_generate=False,output_scores=False)
        self.generation.validate()
        processor_files={}
        # Record effective processor components and the actual chat template.
        for name in ('image_processor','video_processor'):
            obj=getattr(self.processor,name,None)
            processor_files[name]=obj.to_dict() if obj is not None else None
        self.metadata={'model_id':MODEL,'model_revision':REVISION,'processor_revision':REVISION,
                       'generation_config':self.generation.to_dict(),
                       'processor':processor_files,'chat_template':self.processor.chat_template,
                       'tokenizer_class':type(self.processor.tokenizer).__name__,
                       'special_tokens':self.processor.tokenizer.special_tokens_map,
                       'packages':{p:importlib.metadata.version(p) for p in
                                   ('torch','transformers','qwen-vl-utils','accelerate','Pillow')},
                       'python':platform.python_version(),'cuda':torch.version.cuda,
                       'gpu':torch.cuda.get_device_name(0),'dtype_requested':'auto','device_map_requested':'auto',
                       'sampling_seed_policy':'identity+request hash; reset per call, not bitwise guarantee'}
        self.model=None

    def load(self,dest,identity):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration
        # Complete effective metadata already belongs to frozen identity here.
        if identity['effective_model'] != self.metadata: raise ValueError('Effective model configuration mismatch')
        if self.model is None:
            self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL,revision=REVISION,torch_dtype='auto',device_map='auto').eval()
        runtime={'dtype':str(self.model.dtype),'device_map':getattr(self.model,'hf_device_map',{}),
                 'generation_config_sha256':digest(self.generation.to_dict())}
        path=Path(dest)/'loaded_runtime.json'
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=runtime:
            raise ValueError('Loaded dtype/device configuration changed')
        if not path.exists(): write_json(path,runtime)

    def __call__(self,req):
        import torch
        from qwen_vl_utils import process_vision_info
        a,b=req['a'],req['b']
        if req['order']=='BA': a,b=b,a
        content=build_user_content(str(self.root/self.options[a]['image_path_relative']),
             str(self.root/self.options[b]['image_path_relative']),self.context,'choice_only')
        converted=[]
        for block in content:
            converted.append({'type':'image','image':block['image_url']['url']} if block['type']=='image_url' else block)
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':converted}]
        rendered=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,videos=process_vision_info(messages)
        inputs=self.processor(text=[rendered],images=images,videos=videos,padding=True,return_tensors='pt').to(self.model.device)
        torch.manual_seed(req['seed']); torch.cuda.manual_seed_all(req['seed'])
        torch.cuda.synchronize()
        import time
        start=time.perf_counter()
        with torch.inference_mode():
            ids=self.model.generate(**inputs,generation_config=self.generation)
        torch.cuda.synchronize()
        tokens=ids[0,len(inputs.input_ids[0]):]
        raw=self.processor.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        eos=self.generation.eos_token_id
        eos_ids=set(eos if isinstance(eos,list) else [eos])
        ended=bool(len(tokens) and int(tokens[-1]) in eos_ids)
        truncated=len(tokens)>=self.generation.max_new_tokens and not ended
        return {'raw':raw,'truncated':truncated,'generated_tokens':tokens.tolist(),
                'finish_reason':'length' if truncated else 'eos' if ended else 'other',
                'generation_seconds':time.perf_counter()-start,
                'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
                'rendered_prompt_sha256':digest(rendered)}
