"""根据校验过的结果构建本地浏览器实验页，引用原始 PNG，不改变像素。"""
import csv
import json
import shutil
from pathlib import Path
import statistics
import hashlib
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"results"


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def build():
    data=[r for split in ("v1","v2") for r in read(OUT/split/"per_image.csv")]
    rows={}
    for split in ("v1","v2","combined"):
        for mode in ("input","scaled","base","pre","projected"):
            if mode=="pre" and split!="v1":
                continue
            group=[r for r in data if r["method"]==mode and (split=="combined" or split==r["split"])]
            fields=["psnr","ssim","lpips"]+(["seconds"] if group[0]["seconds"] else [])
            rows[split,mode]=dict(split=split,method=mode,n=len(group),
                **{k:statistics.mean(float(r[k]) for r in group) for k in fields},
                peak_MiB=max(float(r["peak_MiB"] or 0) for r in group) or "",
                same=sum(int(r["max_diff"])==0 for r in group))
    with (OUT/"combined.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["split","method","n","psnr","ssim","lpips","seconds","peak_MiB","same"])
        w.writeheader()
        w.writerows(rows.values())
    print(json.dumps([v for (s,m),v in rows.items() if s!="v1"],indent=2))
    for split in ("v1","v2","combined"):
        def times(mode):
            return {(r["split"],r["name"]):float(r["seconds"]) for r in data if r["method"]==mode and (split=="combined" or r["split"]==split)}
        x,y=times("base"),times("projected")
        delta=[x[k]-y[k] for k in x]
        print(split,"faster",sum(d>0 for d in delta),"median gain (ms)",1000*statistics.median(delta))
    demo=OUT/"examples"
    demo.mkdir(exist_ok=True)
    samples={}
    for gt in sorted((ROOT/"testset-small/gt").glob("*.png")):
        name=gt.name
        path=ROOT/"output/v2/projected"/name
        img=np.asarray(Image.open(path))
        record=next(r for r in read(OUT/"v2/run.csv") if r["name"]==name and r["method"]=="projected")
        assert hashlib.sha256(img[...,::-1].tobytes()).hexdigest()==record["sha256"]
        reference=np.asarray(Image.open(ROOT/"testset-small/ours"/name))
        diff=np.abs(img.astype(int)-reference)
        samples[name]=[round(float(diff.mean()),4),int(diff.max())]
        shutil.copyfile(path,demo/name)
    (OUT/"author_comparison.json").write_text(json.dumps(samples,indent=2)+"\n",encoding="utf8")
    base=rows["combined","base"]
    fast=rows["combined","projected"]
    values={"N":str(base["n"]),"SAME":str(fast["same"]),
            "SAVE":f'{(1-fast["seconds"]/base["seconds"])*100:.2f}%',
            "MEM":f'{base["peak_MiB"]-fast["peak_MiB"]:.1f}'}
    table=[]
    for split, label in [("v1","LOLv1"),("v2","LOLv2-Real"),("combined","合并")]:
        a,b=rows[split,"base"],rows[split,"projected"]
        line=[label,str(a['n']),f'{a["psnr"]:.4f}',f'{a["ssim"]:.4f}',f'{a["lpips"]:.4f}',f'{a["seconds"]:.3f} s',f'{b["seconds"]:.3f} s']
        table.append("<tr>"+"".join("<td>"+c+"</td>" for c in line)+"</tr>")
    page=(HERE/"page.html").read_text(encoding="utf8")
    values.update(TABLE="".join(table),OPTIONS="".join(f'<option>{n}</option>' for n in sorted(samples,reverse=True)))
    for k,v in values.items():
        page=page.replace("@"+k+"@",v)
    (OUT/"index.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    build()
