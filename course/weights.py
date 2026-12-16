"""下载固定版本的 SD 1.5 组件，按官方 LFS 散列核验权重。"""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import shutil
from urllib.request import urlopen

REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
HASHES = {
    "unet/diffusion_pytorch_model": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "text_encoder/model": "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
}
FILES = ["scheduler/scheduler_config.json","tokenizer/merges.txt","tokenizer/vocab.json",
         "tokenizer/tokenizer_config.json","tokenizer/special_tokens_map.json",
         "text_encoder/config.json","unet/config.json"]


def fetch(url,dest,checksum=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and checksum:
        with dest.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()==checksum:
                return
    tmp = dest.with_suffix(dest.suffix+".part")
    with urlopen(url,timeout=120) as source,tmp.open("wb") as target:
        shutil.copyfileobj(source,target,1024*1024)
    if checksum:
        with tmp.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=checksum:
                raise IOError(f"权重校验失败 {dest}")
    tmp.replace(dest)
    print(dest,flush=True)


if __name__ == "__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("../sd15"))
    p.add_argument("--endpoint",default="https://huggingface.co")
    args=p.parse_args()
    url=args.endpoint.rstrip("/")+"/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/"+REV+"/"
    for f in FILES:
        fetch(url+f,args.out/f)
    for f,checksum in HASHES.items():
        fetch(url+f+".fp16.safetensors",args.out/(f+".safetensors"),checksum)
