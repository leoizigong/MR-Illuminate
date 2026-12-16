"""核对 QuadPrior 官方文件，只提取本实验需要的 VAE 权重。"""
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict

import torch

EXPECTED = "43a1143cbf83e4823db6303bf914fca5b7a8f8d25c43ab12554d5ad6d44ade70"


class Metadata:
    """仅接收随训练保存的配置元数据，不加载配置模块或运行其方法。"""
    pass


def extract(src, dst):
    with src.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != EXPECTED:
            raise ValueError("QuadPrior SHA256 不匹配，停止提取")
    names = ["omegaconf.dictconfig.DictConfig", "omegaconf.base.Metadata",
             "omegaconf.listconfig.ListConfig", "omegaconf.base.ContainerMetadata",
             "typing.Any", "omegaconf.nodes.AnyNode"]
    allowed = [dict, list, int, defaultdict, *[(Metadata, n) for n in names]]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    weights = {k: v.half() for k,v in ck["state_dict"].items() if k.startswith("my_vae.")}
    if not weights or not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("权重为空或有非有限值")
    torch.save({"state_dict":weights}, dst)
    print("VAE tensors",len(weights),"bytes",dst.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("dst",type=Path)
    args = p.parse_args()
    extract(args.src, args.dst)
