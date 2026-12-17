"""合并查新分支，标记最有可能推翻候选创新的证据，生成可复核的文献矩阵。"""
import argparse
from pathlib import Path
import csv
from collections import Counter
from agent import HERE, read, normalize


def rank(runs):
    papers={}
    for name,run in runs:
        for d in run["docs"]:
            title=normalize(d["title"])
            row=papers.setdefault(title,dict(title=d["title"],url=d["url"],year=d["year"],
                                   groups=set(),words=set(),sources=set()))
            row["groups"].add(name)
            row["words"].update(normalize(w) for words in d["hits"].values() for w in words)
            row["sources"].update(d["sources"])
    for item in papers.values():
        terms=normalize(item["title"])+" "+" ".join(sorted(item["words"]))
        # 优先查同时报道反演注入和减少运算的工作，只有领域相似的记录保留在表尾。
        for label,words in {
           "inversion":["inversion","ddim"],"injection":["injection","replacement"],
           "reuse":["cache","caching","reuse","projection"],
           "skip":["skip","redundant computation","acceleration","accelerating"],
           "exact":["equivalent","lossless","exact"],"llie":["low light","illumination"]}.items():
            item[label]=int(any(w in terms for w in words))
        item["priority"]=sum(item[k] for k in ("inversion","injection","reuse","skip","exact","llie"))
        if (item["injection"] or item["inversion"]) and (item["skip"] or item["reuse"]):
            item["priority"]+=3
        for key in ("groups","sources","words"):
            item[key]=" / ".join(sorted(item[key]))
    return sorted(papers.values(),key=lambda p:(-p["priority"],p["title"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="包含 evidence 和 efficiency 两个检索目录的路径")
    root = parser.parse_args().root
    runs=[(d,read(root/d/"search.json")) for d in ("evidence","efficiency")]
    records=rank(runs)
    if not records:
        raise SystemExit("无文献可供分析")
    with (root/"matrix.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    axes=["inversion","injection","reuse","skip","exact","llie"]
    counts=Counter(k for r in records for k in axes if r[k])
    all_hits=sum(all(r[k] for k in axes) for r in records)
    lines=["# 反例优先阅读清单","",f"共 {sum(len(r['steps']) for _,r in runs)} 轮，合并后 {len(records)} 个题名。六组均出现的记录有 {all_hits} 条。",
           "","只检查题名及已保存的命中词。1 表示文本出现线索，0 表示未匹配。不能用 0 判断正文没有该方法。",
           "","[完整矩阵](matrix.csv) · [低光检索](evidence/review.md) · [加速检索](efficiency/review.md)","",
           "|文献|反演|注入|复用|跳算|精确|低光|","|---|---|---|---|---|---|---|"]
    for r in records[:12]:
        lines.append("|["+r["title"].replace("|","/")+"]("+r["url"]+")|"+"|".join(str(r[k]) for k in axes)+"|")
    lines+=["","## 下一轮应优先排除的情形",""]
    for name,indices,advice in [
        ("注入结合缓存",["injection","reuse"],"检查它缓存相邻时间步，还是同层反演输出。"),
        ("无损跳算",["exact","skip"],"确认等价指逐像素一致，还是感知分数接近。"),
        ("低光反演",["llie","inversion"],"检查跳过的路径是否包含输出投影和缓存释放。")]:
        subset=[r for r in records if all(r[k] for k in indices)]
        lines.append(f"- {name}共同命中 {len(subset)} 条。"+advice+
                     (f"先看 [{subset[0]['title']}]({subset[0]['url']})。" if subset else "需要扩大同义词范围。"))
    lines+=["","## 从线索到可证伪实验","",
       "固定相同权重、时间步和输入，比较原版、只跳过注意力、再跳过输出投影。任何通道出现像素差异，都需撤回该配置的逐像素等价结论。实测提速若小于波动，只报告操作数变化。"]
    (root/"prior_art.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(records),counts,all_hits)


if __name__=="__main__":
    main()
