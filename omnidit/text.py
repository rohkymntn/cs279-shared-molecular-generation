# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Cache a frozen pretrained text encoder; train cross-attention in the DiT."""
import argparse,json
from pathlib import Path
import torch
from .data import load_manifest


def build_cache(root,model_id='google-t5/t5-small',device='cpu',batch_size=32):
    from transformers import AutoTokenizer,T5EncoderModel
    from huggingface_hub import model_info
    metadata_path=Path(root)/'text_encoder.json'
    existing=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    revision=existing['revision'] if existing.get('model')==model_id else model_info(model_id).sha
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision)
    model=T5EncoderModel.from_pretrained(model_id,revision=revision).to(device).eval()
    captions=sorted({r['caption'] for r in load_manifest(root)}|{''});cache={}
    cache_path=Path(root)/'text_features.pt';metadata_path=Path(root)/'text_encoder.json'
    if cache_path.exists() and metadata_path.exists():
        metadata=json.loads(metadata_path.read_text())
        if metadata['model']==model_id and metadata['revision']==revision:
            cache=torch.load(cache_path,map_location='cpu',weights_only=True)
    captions=[text for text in captions if text not in cache]
    for start in range(0,len(captions),batch_size):
        texts=captions[start:start+batch_size]
        inputs=tokenizer(texts,return_tensors='pt',padding=True,truncation=True,max_length=96).to(device)
        with torch.no_grad():features=model(**inputs).last_hidden_state.cpu().half()
        for text,feature,mask in zip(texts,features,inputs.attention_mask.cpu()):cache[text]=feature[mask.bool()]
        if start%320==0:print(json.dumps({'text_encoded':start+len(texts),'total':len(captions)}),flush=True)
    root=Path(root);torch.save(cache,root/'text_features.pt')
    (root/'text_encoder.json').write_text(json.dumps({'model':model_id,'revision':revision,'frozen':True,'max_tokens':96,'captions':len(cache)},indent=2))


def encode_prompt(prompt,root,device='cpu'):
    from transformers import AutoTokenizer,T5EncoderModel
    metadata=json.loads((Path(root)/'text_encoder.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(metadata['model'],revision=metadata['revision'])
    encoder=T5EncoderModel.from_pretrained(metadata['model'],revision=metadata['revision']).to(device).eval()
    tokens=tokenizer(prompt,return_tensors='pt',truncation=True,max_length=metadata['max_tokens']).to(device)
    with torch.no_grad():return encoder(**tokens).last_hidden_state[0].cpu()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/multimodal');p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args();torch.set_num_threads(4);build_cache(a.root,device=a.device,batch_size=a.batch_size)
