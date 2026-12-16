"""按版本固定测试划分。只下载文件清单中的 LOLv1 / LOLv2-Real 测试对。"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import urlopen
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "data"
BASE = "https://huggingface.co/datasets/apeanut/data4LLIE/resolve/73482cc0cd72f391b265e25e7334fd4acfc69405/"


def fetch(pair):
    path, src = pair
    dest = ROOT/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    for trial in range(4):
        try:
            if not dest.exists():
                with urlopen(BASE+src,timeout=35) as f:
                    b = f.read()
                if not b.startswith(b"\x89PNG"):
                    raise ValueError("PNG expected")
                dest.write_bytes(b)
            with Image.open(dest) as im:
                im.verify()
            return path,hashlib.sha256(dest.read_bytes()).hexdigest()
        except Exception as exc:
            print(path, trial, type(exc).__name__, getattr(exc,"code",""),flush=True)
            time.sleep(2+trial)
    return path,None


if __name__ == "__main__":
    files = json.loads((HERE/"files.json").read_text(encoding="utf8"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = dict(pool.map(fetch,files.items()))
    print("valid",sum(bool(v) for v in result.values()),"/",len(files))
    if not all(result.values()):
        raise SystemExit(1)
    ref=HERE/"hashes.json"
    if ref.exists() and json.loads(ref.read_text(encoding="utf8"))!=result:
        raise ValueError("测试集文件散列不匹配")
    ref.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
