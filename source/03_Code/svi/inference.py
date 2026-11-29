"""Same local-baseline conversion/generation kwargs, without per-call reseeding."""
import time
from pathlib import Path
from svi.qwen import QwenAdapter
from svi.baseline import load_baseline
from svi.prompt_spec import build_user_content
from svi.protocol import digest

class StreetViewModel(QwenAdapter):
    def __init__(self,options,data_root,context):
        start=time.perf_counter();super().__init__(options,data_root,context)
        import torch
        from transformers import GenerationConfig
        generation=GenerationConfig.from_pretrained(self.metadata['model_id'],revision=self.metadata['model_revision'])
        generation.update(max_new_tokens=10,do_sample=True,temperature=1.)
        self.generation=generation
        self.metadata.update(generation_config=generation.to_dict(),sampling_seed_policy='original unseeded-per-call sampling; checkpoint whole RNG trajectory',
            call_overrides={'max_new_tokens':10,'temperature':1.,'do_sample':True},
            converter='locked local Qwen _convert_message',actual_gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        self.setup_seconds=time.perf_counter()-start;self.converter=load_baseline()['convert_message']

    def __call__(self,req):
        if req['context']!=self.context:raise ValueError('Adapter request context mismatch')
        import torch
        from qwen_vl_utils import process_vision_info
        a,z=req['a'],req['b']
        if req['order']=='BA':a,z=z,a
        content=build_user_content(str(self.root/self.options[a]['image_path_relative']),str(self.root/self.options[z]['image_path_relative']),self.context,'choice_only')
        messages=self.converter([{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':content}])
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        image_inputs,video_inputs=process_vision_info(messages)
        inputs=self.processor(text=[text],images=image_inputs,videos=video_inputs,padding=True,return_tensors='pt').to(self.model.device)
        torch.cuda.synchronize();start=time.perf_counter()
        # Exactly the locked local agent's generate overrides. No manual_seed call.
        generated=self.model.generate(**inputs,max_new_tokens=10,do_sample=True,temperature=1.)
        torch.cuda.synchronize();tokens=generated[0,len(inputs.input_ids[0]):]
        raw=self.processor.batch_decode([tokens],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        eos=self.model.generation_config.eos_token_id;eos_set=set(eos if isinstance(eos,list) else [eos])
        ended=bool(len(tokens) and int(tokens[-1]) in eos_set)
        return {'raw':raw,'tokens':tokens.tolist(),'truncated':len(tokens)>=10 and not ended,
                'finish_reason':'eos' if ended else 'length' if len(tokens)>=10 else 'other',
                'generation_seconds':time.perf_counter()-start,'rendered_prompt_sha256':digest(text),
                'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
