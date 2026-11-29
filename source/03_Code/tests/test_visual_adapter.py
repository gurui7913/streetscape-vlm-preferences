import unittest,ast,base64
from pathlib import Path
from typing import List,Dict,Any
from PIL import Image
from svi.prompt_spec import build_user_content,PURPOSE_SENTENCES
import compute_utilities.templates as templates

class VisualAdapterTests(unittest.TestCase):
    def test_general_content_equals_locked_visual_builder(self):
        root=Path(__file__).resolve().parents[2];code=root/'03_Code'
        scope={k:v for k,v in vars(templates).items() if k.startswith('multimodal_')}
        scope.update(_PILImage=Image,b64encode=base64.b64encode,List=List,Dict=Dict,Any=Any)
        for filename,names in [('compute_utilities/llm_agent.py',{'_encode_image'}),('compute_utilities/utils.py',{'_detect_image_type','build_multimodal_content'})]:
            path=code/filename;tree=ast.parse(path.read_text(encoding='utf8'))
            nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
            exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
        import json
        d=json.loads((root/'01_Data/pilot/candidate_design.json').read_text(encoding='utf8'))
        a,z=[str(root/'01_Data'/r['option']['image_path_relative']) for r in d['images'][:2]]
        original=scope['build_multimodal_content'](a,z,False)
        self.assertEqual(original,build_user_content(a,z,'general','choice_only'))
        for context in ('utilitarian','leisure'):
            content=build_user_content(a,z,context,'choice_only')
            content[0]['text']=content[0]['text'].replace(PURPOSE_SENTENCES[context]+' ','')
            self.assertEqual(original,content)

if __name__=='__main__':unittest.main()
