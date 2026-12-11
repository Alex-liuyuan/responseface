"""Pinned Qwen assets, native vision-grid count and a predeclared reserve margin.

Verified against saved provider usage before activation; every live response is
still reconciled. A provider/template change invalidates the contract and stops
execution. This is not an assertion about undocumented future gateway behavior.
"""
from pathlib import Path
import base64,io,json,math,hashlib,functools
from PIL import Image
from transformers import AutoTokenizer
from budgeted.budget import PromptQuote,prompt_identity
from core.contracts import FatalRunError
HERE=Path(__file__).resolve().parent
MODEL='qwen3.5-35b-a3b'
MARGIN=256


def smart_resize(height,width,factor,min_pixels,max_pixels):
    if min(height,width)<1 or max(height,width)/min(height,width)>200:raise ValueError('Unsupported image aspect ratio')
    h=round(height/factor)*factor;w=round(width/factor)*factor
    if h*w>max_pixels:
        beta=math.sqrt(height*width/max_pixels)
        h=max(factor,math.floor(height/beta/factor)*factor);w=max(factor,math.floor(width/beta/factor)*factor)
    elif h*w<min_pixels:
        beta=math.sqrt(min_pixels/(height*width))
        h=math.ceil(height*beta/factor)*factor;w=math.ceil(width*beta/factor)*factor
    return h,w


class Counter:
    def __init__(self,activate=True):
        for item in json.loads((HERE/'ASSET_PROVENANCE.json').read_text()):
            assert hashlib.sha256((HERE/'tokenizer'/item['file']).read_bytes()).hexdigest()==item['sha256']
        self.tokenizer=AutoTokenizer.from_pretrained(HERE/'tokenizer',local_files_only=True,trust_remote_code=False)
        self.image_config=json.loads((HERE/'tokenizer/preprocessor_config.json').read_text())
        self.activate=activate
        if activate:
            certificate=json.loads((HERE/'COUNTER_VALIDATION.json').read_text())
            assert certificate['passed'] and certificate['requests_checked']>=20
            assert certificate['counter_source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            assert certificate['asset_provenance_sha256']==hashlib.sha256((HERE/'ASSET_PROVENANCE.json').read_bytes()).hexdigest()
            assert certificate['reservation_margin']==MARGIN

    @functools.lru_cache(maxsize=128)
    def image_tokens(self,url):
        if not url.startswith('data:image/'):raise FatalRunError('Only embedded pinned images supported')
        raw=base64.b64decode(url.split(',',1)[1])
        with Image.open(io.BytesIO(raw)) as im:w,h=im.size
        cfg=self.image_config;factor=cfg['patch_size']*cfg['merge_size']
        h,w=smart_resize(h,w,factor,cfg['size']['shortest_edge'],cfg['size']['longest_edge'])
        return (h//factor)*(w//factor)

    def native_count(self,payload):
        if payload['model'].lower()!=MODEL or payload.get('enable_thinking') is not False or payload.get('tools'):
            raise FatalRunError('Unsupported model/thinking/tools counting contract')
        image_extra=0
        for message in payload['messages']:
            content=message['content']
            if isinstance(content,list):
                for item in content:
                    if item['type']=='image_url':
                        if item['image_url'].get('detail','auto')!='auto':raise FatalRunError('Unvalidated image detail mode')
                        image_extra+=self.image_tokens(item['image_url']['url'])-1
                    elif item['type']!='text':raise FatalRunError('Unsupported multimodal item')
        ids=self.tokenizer.apply_chat_template(payload['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)['input_ids']
        return len(ids)+image_extra

    def quote(self,payload):
        native=self.native_count(payload)
        return PromptQuote(prompt_identity(payload),payload['model'],native+MARGIN,
            'qwen35-native-assets-provider-validated-plus256-v1',True,self.activate)


def create_counter(model):
    if model.lower()!=MODEL:raise ValueError('Unexpected model')
    return Counter()
