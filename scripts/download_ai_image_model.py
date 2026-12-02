"""Fetch a pinned safetensors AI-image classifier from the publisher; no remote code."""
import hashlib
import argparse
import json
import os
import shutil
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'backend/models/ai-image-siglip-v1'
REPO='Ateeqq/ai-vs-human-image-detector'
REVISION='60e82406916921b823616bee33397baab38af3f0'
WEIGHT_SHA='ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f'
WEIGHT_BYTES=371567992

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport',choices=['http','xet'],default='xet')
    parser.add_argument('--local-file',type=Path,help='Import an already downloaded weight file after checksum validation')
    parser.add_argument('--hard-link',action='store_true',help='Use a same-volume link for a verified local file to avoid another copy')
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.local_file:
        source=args.local_file.resolve()
        if not source.is_file() or source.stat().st_size!=WEIGHT_BYTES:
            raise ValueError('Local file does not have the expected model size')
        with source.open('rb') as stream:source_sha=hashlib.file_digest(stream,'sha256').hexdigest()
        if source_sha!=WEIGHT_SHA:raise ValueError('Local model checksum mismatch; nothing copied')
        destination=(DEST/'model.safetensors').resolve()
        if source!=destination:
            if destination.exists():
                with destination.open('rb') as stream:existing=hashlib.file_digest(stream,'sha256').hexdigest()
                if existing!=WEIGHT_SHA:raise ValueError('Different destination already exists; original file preserved')
            elif args.hard_link:os.link(source,destination)
            else:shutil.copyfile(source,destination)
        print('Local model checksum verified.',flush=True)
    records={}
    for name in ('README.md','config.json','preprocessor_config.json','model.safetensors'):
        path=DEST/name
        if not path.exists() and name=='model.safetensors' and args.transport=='xet':
            os.environ['HF_HOME']=str(ROOT/'outputs/hf-home-ai-image')
            os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='20'
            os.environ['HF_HUB_ETAG_TIMEOUT']='10'
            from huggingface_hub import hf_hub_download
            print('Downloading pinned weights through Hugging Face Hub/Xet...',flush=True)
            hf_hub_download(repo_id=REPO,filename=name,revision=REVISION,local_dir=DEST,token=False)
        if not path.exists():
            temporary=path.with_suffix(path.suffix+'.partial')
            request=urllib.request.Request(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true',headers={'User-Agent':'DeepShieldAI-local-development'})
            with urllib.request.urlopen(request,timeout=20) as source,temporary.open('wb') as output:
                count=0
                while chunk:=source.read(1024*1024):
                    count+=len(chunk)
                    if count>380_000_000:raise ValueError('Unexpected model file size')
                    output.write(chunk)
                    if name=='model.safetensors' and count//(25*1024*1024)!=(count-len(chunk))//(25*1024*1024):
                        print(f'Weights: {count//(1024*1024)} MiB',flush=True)
            temporary.replace(path)
        with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if name=='model.safetensors' and (digest!=WEIGHT_SHA or path.stat().st_size!=WEIGHT_BYTES):
            raise ValueError('Model weight checksum mismatch')
        records[name]={'sha256':digest,'bytes':path.stat().st_size}
        print(name,path.stat().st_size,flush=True)
    manifest={'repository':REPO,'revision':REVISION,'publisher_license':'apache-2.0',
              'source_url':f'https://huggingface.co/{REPO}/tree/{REVISION}',
              'files':records,'labels':{'ai':0,'hum':1},'probability_calibrated':False,
              'limitations':['Publisher notes reports of overfitting.','No independent project evaluation yet.']}
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Pinned model downloaded and verified.',flush=True)

if __name__=='__main__':main()
