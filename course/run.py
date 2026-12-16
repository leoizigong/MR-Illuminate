"""实测上游与两种等价注入实现，同一模型内轮换运行顺序。"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import diffusers
import transformers
import xformers
from diffusers import UNet2DConditionModel
from transformers import CLIPTokenizer, CLIPTextModel

from replay import replay
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import main as upstream


class LocalEnhancer(upstream.DiffusionPriorEnhancer):
    """离线读取原路径实际使用的模块，不依赖已迁移的模型标识符。"""
    def _build_pipeline(self):
        def load(cls, part):
            return cls.from_pretrained(str(Path(upstream.DEFAULT_MODEL_ID)/part),
                                       local_files_only=True, torch_dtype=self.weight_dtype,
                                       use_safetensors=True).to(self.device)
        unet = load(UNet2DConditionModel, "unet")
        unet.enable_xformers_memory_efficient_attention()
        return SimpleNamespace(vae=self._load_custom_vae(), unet=unet,
            tokenizer=CLIPTokenizer.from_pretrained(str(Path(upstream.DEFAULT_MODEL_ID)/"tokenizer"),
                                                     local_files_only=True),
            text_encoder=load(CLIPTextModel, "text_encoder"))

    def _autocast_context(self):
        # 上游 CUDA autocast 写为 float32，现代 PyTorch 会关闭混合精度，和半精度权重不匹配。
        return torch.autocast("cuda",dtype=torch.float16)


def evaluate(model, path, mode, steps):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad(), replay(model, mode) as stats:
        output = model.process(path)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if mode != "base" and (stats["hits"] != 9*steps or stats["stored"] != 9*steps):
        raise RuntimeError(f"缓存数量异常 {stats}")
    if np.ptp(output) == 0 or output.shape != cv2.imread(str(path)).shape:
        raise ValueError(f"无效输出 {path}")
    return output, dict(seconds=round(seconds,6), peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,2),
                        sha256=hashlib.sha256(output.tobytes()).hexdigest(), **stats)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sd", default="../sd15")
    p.add_argument("--ckpt", default="vae-ckpt/vae16.pt")
    p.add_argument("--images", default="data/v1/low")
    p.add_argument("--out", default="output/v1")
    p.add_argument("--modes", nargs="+", choices=["base","pre","projected"], default=["base","projected"])
    p.add_argument("--limit",type=int)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--steps",type=int,default=25)
    p.add_argument("--cap",type=float,default=.37)
    p.add_argument("--warmup", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("请指定一张可用的 CUDA 卡")
    torch.cuda.set_per_process_memory_fraction(args.cap)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    upstream.DEFAULT_MODEL_ID = str(Path(args.sd).resolve())
    upstream.seed_everything(1)
    dest = Path(args.out)
    dest.mkdir(parents=True,exist_ok=True)
    info = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                python=platform.python_version(),diffusers=diffusers.__version__,
                xformers=xformers.__version__,transformers=transformers.__version__,
                numpy=np.__version__,opencv=cv2.__version__,args=vars(args))
    print(json.dumps(info),flush=True)
    (dest/"run.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    paths = sorted(upstream.find_image_paths(args.images))[:args.limit]
    if not paths:
        raise ValueError("没有测试输入")
    model = LocalEnhancer(upstream.InferenceConfig(checkpoint_path=args.ckpt,img_dir_path=args.images,
                          save_dir=args.out,scaled_save_dir=str(dest/"scaled"),n_timesteps=args.steps))
    if args.warmup:
        for mode in args.modes:
            evaluate(model, paths[0], mode,args.steps)
    with (dest/"run.csv").open("w",newline="",encoding="utf8") as f:
        writer = None
        for rep in range(args.repeats):
            for i,path in enumerate(paths):
                images = {}
                shift = (i+rep)%len(args.modes)
                for mode in args.modes[shift:]+args.modes[:shift]:
                    img,stats = evaluate(model,path,mode,args.steps)
                    images[mode] = img
                    upstream.save_output_image(dest/mode,path,img)
                    row = dict(repeat=rep,name=path.name,method=mode,**stats)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print("RESULT",json.dumps(row),flush=True)
                if "base" in images:
                    for mode,img in images.items():
                        if not np.array_equal(img,images["base"]):
                            diff = cv2.absdiff(images["base"],img)
                            print("MISMATCH",path.name,mode,int(diff.max()),float(diff.mean()),flush=True)
    print("DONE",len(paths),args.modes,flush=True)


if __name__ == "__main__":
    run()
