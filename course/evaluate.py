"""逐图复核原始像素、分支等价性与 LOL 配对指标。只对通过校验的图像汇总。"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import lpips
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from evaluation.eval_paired import calculate_psnr, calculate_ssim


def rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def evaluate(split, model):
    out = ROOT/"output"/split
    data = ROOT/"data"/split
    dest = HERE/"results"/split
    dest.mkdir(parents=True,exist_ok=True)
    info = json.loads((out/"run.json").read_text(encoding="utf8"))
    modes = info["args"]["modes"]
    names = sorted(p.name for p in (data/"high").glob("*.png"))
    if len(names) != {"v1":15, "v2":100}[split]:
        raise ValueError("测试集不完整")
    with (out/"run.csv").open(encoding="utf8") as f:
        timings = list(csv.DictReader(f))
    by_image = {(r["name"],r["method"]):r for r in timings}
    if len(timings) != len(names)*len(modes) or len(timings)!=len(by_image):
        raise ValueError("每张图每个模式应有一次输出")
    hashes=json.loads((HERE/"hashes.json").read_text(encoding="utf8"))
    rows = []
    def tensor(x):
        return torch.from_numpy(x.copy()).permute(2,0,1).float().unsqueeze(0)/127.5-1
    for name in names:
        for group in ("low","high"):
            src = data/group/name
            if hashlib.sha256(src.read_bytes()).hexdigest()!=hashes[f"{split}/{group}/{name}"]:
                raise IOError(src)
        gt = rgb(data/"high"/name)
        low = rgb(data/"low"/name)
        base = rgb(out/"base"/name)
        cache = {}
        for mode in ["input","scaled",*modes]:
            if mode=="input":
                img = low
            elif mode=="scaled":
                img = np.clip(low.astype(np.float32)*(90./max(float(low.mean()),1e-8)),0,255).astype(np.uint8)
            else:
                img = rgb(out/mode/name)
            if img.shape != gt.shape:
                raise ValueError("尺寸不一致")
            digest = hashlib.sha256(img[...,::-1].tobytes()).hexdigest()
            if mode in modes and by_image[name,mode]["sha256"]!=digest:
                raise ValueError("回传像素与工作站记录不符")
            if digest not in cache:
                cache[digest] = (calculate_psnr(gt.astype(np.float32)/255,img.astype(np.float32)/255),
                                 calculate_ssim(gt,img),model(tensor(gt),tensor(img)).item())
            psnr,ssim,distance=cache[digest]
            delta = np.abs(img.astype(np.int16)-base)
            t = by_image.get((name,mode),{})
            rows.append(dict(split=split,name=name,method=mode,psnr=psnr,ssim=ssim,lpips=distance,
                             max_diff=int(delta.max()),changed_elements=int(np.count_nonzero(delta)),
                             seconds=t.get("seconds",""),peak_MiB=t.get("peak_MiB","")))
    write_csv(dest/"per_image.csv",rows)
    summary=[]
    for mode in ["input","scaled",*modes]:
        actual=[r for r in rows if r["method"]==mode]
        avg={k:float(np.mean([float(r[k]) for r in actual])) for k in ("psnr","ssim","lpips")}
        summary.append(dict(split=split,method=mode,n=len(actual),**avg,
                   identical=sum(r["max_diff"]==0 for r in actual),
                   max_diff=max(r["max_diff"] for r in actual),
                   mean_sec=float(np.mean([float(r["seconds"]) for r in actual])) if mode in modes else "",
                   peak_MiB=max(float(r["peak_MiB"]) for r in actual) if mode in modes else ""))
        print(summary[-1],flush=True)
    write_csv(dest/"summary.csv",summary)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("splits",nargs="+",choices=["v1","v2"])
    args=p.parse_args()
    torch.set_num_threads(4)
    metric=lpips.LPIPS(net="alex",version="0.1",verbose=False).eval()
    for split in args.splits:
        evaluate(split,metric)
