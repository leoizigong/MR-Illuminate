[单独阅读课程报告](report.md) · [原项目说明](#upstream)

# MR. Illuminate 低光图像增强复现与自注意力加速

**MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior, CVPR, 2026**

在工作站 7 的 RTX 3090 上复现 LOLv1 和 LOLv2-Real 的配对增强实验。我发现，作者代码在采样时先计算自注意力，再用反演时的结果覆盖这次计算。对满足完整覆盖条件的分支，直接复用反演阶段的投影输出后，**115 张结果均与本次基线逐像素相同**。平均单图耗时下降 **4.06%**，PyTorch 峰值已分配显存减少 **306.54 MiB**。

[论文 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Cho_MR._Illuminate_Zero-Shot_Low-Light_Image_Enhancement_with_Diffusion_Prior_CVPR_2026_paper.pdf) · [作者源码](https://github.com/joshua-cho-story/MR-Illuminate) · [查新 Agent](course/agent.py) · [反例检索清单](course/prior_art.md) · [逐方法结果](course/results/combined.csv)

![工作站推理输出和本地指标汇总页截图](course/results/run.png)

在本地浏览器打开[交互结果页](course/results/index.html)，可切换五个来自作者仓库的成对场景。中列为本次工作站输出。原始运行日志见 [LOLv1](course/results/v1/gpu.log) 和 [LOLv2-Real](course/results/v2/gpu.log)。

## 1　选题与实验范围

| 核验项 | 依据 |
|---|---|
| 论文 | Joshua Cho、Sara Aghajanzadeh、Zhen Zhu、David Forsyth，CVPR 2026 主会，第 8460–8470 页。[补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cho_MR._Illuminate_Zero-Shot_CVPR_2026_supplemental.pdf) |
| CCF 等级 | [课程指定目录](https://ccf.atom.im/v7/)将 CVPR 列入人工智能 A 类会议。可对照 [CCF 人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/) |
| 代码发布 | [首次源码提交](https://github.com/joshua-cho-story/MR-Illuminate/commit/387a2f5ead4633e2a6062fb30d1b3764532bd586)与作者 README 均为 2026-08-10。按 2026-12-17 以及预计 2027-01-20 提交日计算，均在 12 个月内 |
| 版本 | 本次基于 [013e013](https://github.com/joshua-cho-story/MR-Illuminate/tree/013e013e0ab2112dfa5d43f2dc87d34aee4ee328)，保留项目 [MIT 许可](LICENSE)。外部模型和数据适用各自条款 |
| 课程查重 | 尚未取得本届和往届选题表。需用题名、MR. Illuminate、MR-Illuminate 和作者仓库地址交叉核对 |
| 范围 | 复现表 1 的 LOL 配对部分，并补充注意力复用消融。未跑 LSRW、无配对数据集以及自动白平衡实验。零样本推理无需重新训练模型 |

## 2　问题、原文方法与流程

低光场景中，直接提高亮度会放大噪声和色偏。引入扩散先验有助于恢复自然亮度和颜色，却也可能在去噪时改变结构。原文把这两个问题分开处理。

1. **反演**。以空文本为条件，用 QuadPrior VAE 编码输入，再沿 DDIM 反演方向得到带噪潜变量。此时记录上采样块的自注意力特征。
2. **调制**。用高斯噪声样本的各通道均值、标准差替换反演潜变量的对应统计量，调整整体亮度和色彩。
3. **细化**。采样时把反演阶段的空间信息放回相同时间步、相同上采样层，减少结构漂移。原文图 7 比较了不同注入位置，最终采用上采样块自注意力。

```mermaid
flowchart TD
    A["输入低光图像"] --> B["对齐 8 的倍数，必要时将均值提到 30"]
    B --> C["QuadPrior VAE 编码"]
    C --> D["25 步 DDIM 反演"]
    D --> E["原文创新 1 · 高斯统计量调制，式 1"]
    D --> F["保存反演阶段上采样块自注意力特征"]
    E --> G["25 步 DDIM 采样"]
    G --> H{"单张、冻结、自注意力且完全覆盖？"}
    F --> I["原文创新 2 · 按同层同时间步注入，式 2"]
    H -->|常规路径| I
    H -->|满足条件且开启复用| J["课程扩展 · 直接取反演投影并释放该项"]
    F --> J
    I --> K["完成本步其余网络计算"]
    J --> K
    K --> L{"采样结束？"}
    L -->|否| G
    L -->|是| M["VAE 解码并恢复原尺寸"]
    C -. 编码特征 .-> M
    classDef original fill:#deecff,stroke:#3473ae,color:#143553
    classDef proposed fill:#d5f3e5,stroke:#118360,color:#143a30
    class E,I original
    class H,J proposed
```

蓝色为原文方法，绿色为课程扩展。图中的 25 步是整段采样的总次数。对其他层和交叉注意力，仍按上游实现计算。

### 公式与源码对照

下表行号对应本分支添加中文注释后的文件。上游计算入口为 [main.py](main.py)，注意力函数在 [main_utils.py](main_utils.py)，噪声调制在 [noise_init.py](noise_init.py)。原文正文有两个编号公式，其他行按图号或小节定位。

**式 (1) 调制。** 内容潜变量为 $z_T^c$，风格样本为 $z_T^s$。空间维上的统计量逐通道计算。

$$
z_T^a=\sigma(z_T^s)\frac{z_T^c-\mu(z_T^c)}{\sigma(z_T^c)}+\mu(z_T^s)
$$

**式 (2) 注入。** 原文用采样和反演的查询、键和值说明替换关系。

$$
(Q_t,K_t,V_t)_{\mathrm{samp}}\leftarrow(Q_t,K_t,V_t)_{\mathrm{inv}}
$$

| 原文或实验位置 | 文件和行号 | 计算内容与实现差异 |
|---|---|---|
| 第 4 节预处理 | [main.py 291–313](main.py#L291-L313) | 向上对齐宽高，RGB 全局均值在 0 与 30 之间时才提亮。另存的均值 90 缩放图仅作对照 |
| 图 3 编码与解码 | [main.py 318–340](main.py#L318-L340) | 后验均值乘 0.18215，保留编码器隐藏特征，解码前除以同一尺度 |
| 图 3 DDIM 反演 | [main.py 394–444](main.py#L394-L444) | 反向遍历调度时间表，先估计干净潜变量，再合成下一噪声水平的潜变量 |
| 式 (1) 统计量 | [noise_init.py 8–19](noise_init.py#L8-L19) | 将空间展平，方差加 $10^{-5}$ 后开方 |
| 式 (1) 标准化与仿射变换 | [noise_init.py 21–32](noise_init.py#L21-L32)，[main.py 462–470](main.py#L462-L470) | 内容去均值并除以标准差，再按风格统计量变换 |
| 式 (1) 风格形状 | [main.py 488–493](main.py#L488-L493) | 论文描述同形高斯样本，代码固定为 1×4×64×64，种子 145。两者只需批量和通道数一致，本实验保留代码行为 |
| 式 (2) 反演捕获 | [main_utils.py 69–90](main_utils.py#L69-L90) | 代码保存多头合并后、输出投影前的注意力结果，并未分别保存三份 Q、K、V |
| 式 (2) 采样注入 | [main_utils.py 154–181](main_utils.py#L154-L181) | 第 175 行覆盖批中第一个样本，再经过输出投影和 dropout。对单图推理，此时新算的自注意力全部被覆盖 |
| 图 7 层选择 | [main_utils.py 103–118](main_utils.py#L103-L118)，[192–207](main_utils.py#L192-L207) | 三个上采样阶段各三个子块，只有自注意力命中替换 |
| 采样与过程控制 | [main.py 473–540](main.py#L473-L540) | 只在首步进行调制，后续调用 DDIM 采样更新 |
| 课程扩展 | [course/replay.py 5–69](course/replay.py#L5-L69) | 检查复用条件，按层和时间步取用投影，在读取后释放 |

## 3　如何用 Agent 找到并检验改进点

参考[李宏毅机器学习 2026 春 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) 中由 Agent 迭代执行和检查任务的思路。我将每轮任务定义为“找出一项可能否定当前创新主张的已有工作”，以新增题名数量和技术特征命中情况作为反馈。

- [检索器和规划器](course/agent.py) 先从种子短语开始，再选择命中较少的特征。某轮没有新增时转向相邻领域。arXiv 检查题名及摘要，Crossref 只检查题名。失败与零命中分开记录。
- [分析器](course/analyze.py) 合并两个分支，对同时命中“反演或注入”和“复用或跳算”的文献提高阅读优先级。保留完整的 [187 条题名矩阵](course/matrix.csv)，以便复查关键词造成的误判。
- 2026-12-16 实测[第一组 9 轮](course/evidence/review.md)，保留 97 条。[第二组 10 轮](course/efficiency/review.md)，保留 110 条。合并规范化题名后为 187 条。未逐篇精读全部正文。实际检索使用规则规划器，另提供可选本地 Ollama 建议接口。
- [人工核对记录](course/reviewed.json)与自动匹配分开维护。专利来自公开网页检索，Agent 给出继续查询的链接。没有把专利条目混入文献总数。

| 反例或先例 | 对选题的约束 |
|---|---|
| [Plug-and-Play Diffusion Features](https://openaccess.thecvf.com/content/CVPR2023/html/Tumanyan_Plug-and-Play_Diffusion_Features_for_Text-Driven_Image-to-Image_Translation_CVPR_2023_paper.html)、[RIVAL](https://arxiv.org/abs/2305.18729) | 已有反演特征注入和分布对齐，不能把“反演时保存信息”作为独立创新点 |
| [DiTFastAttn](https://arxiv.org/abs/2406.08552) | 已利用邻近时刻相似性加速。本次检查同一时间步跨阶段的完整覆盖条件，不假设相邻步相似 |
| [FeatFix](https://arxiv.org/abs/2607.27842) | 已有精确特征复用与误差修正。需要进一步解释本项目何时能直接消去运算 |
| [CN118536554B](https://patents.google.com/patent/CN118536554B/zh) | 已有窗口注意力及残差共享方案。本次未引入窗口近似 |
| [US20260111733A1](https://patents.google.com/patent/US20260111733A1/en) | 已有基于逐层误差校准的缓存选择。本次用控制流与张量条件决定复用资格 |

**从检索结果到实验选择。** 矩阵排名第一的 [AdaDiffSR](https://arxiv.org/abs/2410.17752v1) 同时命中注入和加速。核对摘要后可知，它按潜空间信息增益动态选择采样时间步，并渐进注入原图特征。本项目若只提出“动态注入以加速”，很难说明差异。因此实验固定所有时间步，专门验证层内被覆盖的计算能否删除。

第二条 [DisCa](https://arxiv.org/abs/2602.05449v3) 命中缓存、加速和 lossless。摘要中的 lossless 描述的是蒸馏目标，缓存则依靠可学习的预测器。单看关键词容易把它误读为缓存结果精确相等。因此本实验除比较平均指标外，逐张核对输出像素。[FeatFix](https://arxiv.org/abs/2607.27842) 更接近候选方案，它用同一输入计算的精确特征替换近似块输出。本项目利用的是原有注入规则强制指定了目标张量，在采样阶段不需要再为核验计算一份精确输出。

**查新结论。** 泛化的“缓存注意力以加速扩散”已有大量先例。候选技术点收窄为同一模型反演和采样间的完整覆盖判定、投影后复用及一次性释放。在已核对资料中尚未确认完全相同的实现。但原仓库已经保存投影前结果，删除无效计算也属于常见优化，这是创造性论证的主要风险。关键词初筛没有覆盖所有同义表达、专利族和独立权利要求，不能证明无人做过，也不能据此判定达到发明专利授权水平。


## 4　扩展方法与消融

### 从完整覆盖条件推导可省略的计算

把反演时某个上采样层的注意力合头结果记作 $H^{inv}_{t,l}$，采样时新算的结果记作 $H^{samp}_{t,l}$，输出投影及缩放记作 $P_l$。原实现先算 $H^{samp}_{t,l}$，再把批量第 0 项换成 $H^{inv}_{t,l}$。批量恰好为 1 时，整个张量只剩反演结果。若层内没有额外残差、投影权重不变、dropout 关闭，则返回值满足

$$
Y^{samp}_{t,l}=P_l(H^{inv}_{t,l})=Y^{inv}_{t,l}.
$$

据此设计三个分支。所有分支使用同一模型和相同噪声。实验没有减少 DDIM 步数，也没有修改文本条件或目标亮度。

| 分支 | 反演缓存 | 采样计算 |
|---|---|---|
| `base` | 保存合头特征 | 调用作者原注入函数，计算后再覆盖 |
| `pre` | 保存合头特征 | 读取并移除该缓存项，执行输出投影和缩放，省去查询、键、值及注意力核 |
| `projected` | 改存已投影的输出，去掉重复副本 | 取用后立即移除，省去上述注意力计算和再次投影 |

**适用边界。** 当前实现限定单进程串行、冻结权重、评估模式、单张输入、无掩码、三维自注意力输入，且层内没有附加残差。键由上采样位置、注意力名、时间步、层号和子块号组成。常规交叉注意力仍走原路径。已缓存投影若遇到条件或形状变化，停止并报告异常，防止误用。每张图的捕获和消费次数均应为 $25\times3\times3=225$。这里省去的是 225 次局部自注意力前向计算，其他 UNet 计算仍需执行。

### 质量复现

使用 [LOL 测试集镜像](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405) 的 LOLv1 eval15 和 LOLv2-Real Test。两者共 115 对，全部为 600×400。仅按文件名配对，未使用训练集，正常曝光图只在评分时读取。按图像等权汇总，两个划分的权重分别为 15/115 和 100/115。

| 方法或数据划分 | 张数 | PSNR ↑，dB | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| 原始低光输入 | 115 | 9.4645 | 0.1984 | 0.5247 |
| 整图缩放到目标均值 90 后截断 | 115 | 17.1948 | 0.4876 | 0.3619 |
| 本次基线，LOLv1 | 15 | 17.5925 | 0.7716 | 0.2067 |
| 本次基线，LOLv2-Real | 100 | 22.3501 | 0.8216 | 0.1728 |
| **本次基线，合并** | **115** | **21.7295** | **0.8150** | **0.1772** |
| **投影后复用，合并** | **115** | **21.7295** | **0.8150** | **0.1772** |
| 原论文表 1 的 LOL 列 | 115 | 21.7393 | 0.8152 | 0.1771 |

**结果解释。** 合并指标与论文的绝对差约为 0.0098 dB、0.00016、0.00011。LOLv1 的 PSNR 比 LOLv2-Real 低约 4.76 dB，因此只看其中一个划分会误判复现质量。对照原始低光和简单缩放，扩散增强在该组数据上提高了三项平均指标。这里没有检验新数据域的泛化性。

**两个不同的比较。** 工作站生成的 `projected` 与本次 `base` 在所有 115 张图上逐像素一致。与作者仓库的 `testset-small/ours` 相比，5 张同名配对图的平均绝对像素差分别在 0.155 至 0.252 之间，最大通道差为 4，取值范围为 0–255。[逐图复核](course/results/author_comparison.json)每项依次记录平均绝对差和最大差。模型运行环境、数值精度和评测实现均可能影响复现，未单独定位差异原因。

以页首展示的 `00789.png` 为例，原图阴影中的车身和木板经增强后清晰可辨。对照真实曝光图，增强图的车身高光更亮，墙面和地面仍有可见噪声。投影复用保持了这类误差，没有改善画质。

### 加速实验

工作站 7 的单张 RTX 3090 上使用半精度推理。对各路径各预热一张图，随后按图片序号轮换分支执行顺序。在 GPU 同步后计时，包含单张输入读取、预处理、模型处理和解码，不包括模型加载、PNG 保存、离线评价。峰值为每次处理时 `torch.cuda.max_memory_allocated()` 的数值，单位 MiB，不等于显卡总占用。

| 数据集 | 方法 | 平均耗时，秒/张 | 峰值显存，MiB | 相对本次基线相同的图像 |
|---|---|---:|---:|---:|
| LOLv1 | base | 1.7250 | 3227.57 | — |
| LOLv1 | pre | 1.6614 | 2921.03 | 15/15 |
| LOLv1 | projected | 1.6578 | 2921.03 | 15/15 |
| LOLv2-Real | base | 1.7486 | 3227.57 | — |
| LOLv2-Real | projected | 1.6772 | 2921.03 | 100/100 |
| 合并 | base | 1.7455 | 3227.57 | — |
| 合并 | projected | 1.6747 | 2921.03 | 115/115 |

合并后的平均耗时减少 70.8 毫秒，逐图耗时差的中位数为 70.2 毫秒，115 张全部更快。峰值显存相对降低约 9.50%。LOLv1 的 `pre` 已获得大部分收益，`projected` 相比它仅再节省约 3.7 毫秒。两个扩展都在消费后释放缓存，尚未单独测量“只释放、不跳算”路径，不能把全部显存差归因于免去计算。

预热后，每张图在各个分支上只正式运行一次。共享工作站负载、内核版本和分辨率都可能影响耗时。原文表 1 使用 A10 和另一套计时口径，不能直接以两台机器的时间差声称算法加速。

[LOLv1 逐图指标](course/results/v1/per_image.csv) · [LOLv2 逐图指标](course/results/v2/per_image.csv) · [LOLv1 计时与哈希](course/results/v1/run.csv) · [LOLv2 计时与哈希](course/results/v2/run.csv) · [8 项测试](course/results/tests.txt)



## 5　复现操作

以下命令从课程分支仓库根目录执行，使用 Linux、Bash 和一张支持半精度及 xFormers 的 NVIDIA 显卡。只查看报告、交互页和查新快照时无需准备模型。

### 5.1　查新 Agent

离线模式只需 Python 3.11 标准库。下面的命令从两份已保存的 JSON 重建检索记录和比较矩阵，适合课堂复查。

```bash
python -X utf8 course/agent.py
python -X utf8 course/agent.py --config course/replay.json --out course/efficiency
python -X utf8 course/analyze.py
```

联网查询使用 arXiv 和 Crossref。下面把新结果写到独立目录，保留报告引用的原始检索记录。每个目录的 `search.json` 保存配置、查询过程、来源和命中词，`review.md` 给出阅读优先级和专利查询入口。

```bash
python -X utf8 course/agent.py --live --rounds 9 --size 12 --out course/live/evidence
python -X utf8 course/agent.py --live --config course/replay.json --rounds 10 --size 12 --out course/live/efficiency
python -X utf8 course/analyze.py --root course/live
```

要换题，复制[低光配置](course/topic.json)或[加速配置](course/replay.json)，改写候选主张 `idea`、领域 `topic`、种子 `seeds`、相邻领域 `neighbors` 和特征词组 `features`，再指定 `--config` 和新目录。联网模式会发送检索词，避免加入保密材料。已安装本地模型时可追加 `--ollama 模型名`，此可选路径未经本实验验证。合并脚本默认读取 `course/evidence` 和 `course/efficiency`，重新统计前应先核对来源失败记录。

### 5.2　推理环境

```bash
conda create -n mr-course python=3.11 -y
conda activate mr-course
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r course/requirements-gpu.txt
python -m pip check
python -m xformers.info
```

[工作站运行记录](course/results/v1/run.json)中，Python 为 3.11.15，PyTorch 为 2.8.0+cu129，xFormers 为 0.0.32.post2，Diffusers 为 0.17.1，Transformers 为 4.30.2，NumPy 为 1.26.4。实际 OpenCV 为 5.0.0。[重建环境依赖表](course/requirements-gpu.txt)选用兼容 NumPy 1.x 的无界面 OpenCV 4.10.0.84，未对这一版本组合单独重跑全量实验。

### 5.3　数据集和权重

```bash
python course/data.py
python course/weights.py --out ../sd15
mkdir -p vae-ckpt
python -m gdown 141BfDqsrhAx_UkMurfAvk0lGsKRhSTvi -O 'vae-ckpt/main-epoch=00-step=7000.ckpt'
python course/extract.py 'vae-ckpt/main-epoch=00-step=7000.ckpt' vae-ckpt/vae16.pt
```

- **LOL**。按[文件清单](course/files.json)下载 230 个 PNG，核对[文件散列](course/hashes.json)。`data/v1` 和 `data/v2` 各含 `low`、`high`，同名图为一对。完整性检查应显示 `valid 230 / 230`。
- **Stable Diffusion 1.5**。原模型标识已迁移。[下载脚本](course/weights.py)固定[模型版本](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)，仅取 UNet、CLIP 文本编码器、分词器和调度配置。可用 `--endpoint` 指向可用镜像。实测从镜像主分支获取，两个半精度权重的 SHA-256 与固定版本一致。
- **[QuadPrior](https://drive.google.com/drive/folders/1QysKcHopXn8knuF41N6Oz8eT_uHM63cn)**。用[提取脚本](course/extract.py)核对原始文件的 SHA-256，通过 `weights_only=True` 提取 258 个 `my_vae.` 参数张量并转成半精度。仓库不包含测试集全量文件或模型权重。

### 5.4　推理与评价

```bash
export CUDA_VISIBLE_DEVICES=0
python -B course/run.py --images data/v1/low --out output/v1 --modes base pre projected --warmup
python -B course/run.py --images data/v2/low --out output/v2 --modes base projected --warmup
python -B course/evaluate.py v1 v2
for split in v1 v2
do
  cp "output/$split/run.csv" "output/$split/run.json" "course/results/$split/"
done
python -B course/dashboard.py
python -B course/test_course.py
```

1. 将卡号改为可用设备，进程只应看到一张卡。默认 `--cap 0.37` 限制 PyTorch 可分配显存比例，显存较小的设备需按可用容量调整。可先加 `--limit 1 --out output/smoke` 试运行。全量评分使用默认 `--repeats 1`，不加 `--limit`。如果已有完整输出包，解压至仓库根目录并准备好 LOL 数据后，可从评价命令开始。
2. [课程入口](course/run.py#L27-L44)复用作者推理流程，按本地路径加载实际使用的组件。上游 CUDA 自动混合精度指定 float32，在当前环境会关闭自动混合精度，因此三个分支均使用 float16 自动混合精度。空文本、全局种子 1、风格种子 145、反演和采样各 25 步。`output/v1` 和 `output/v2` 分别保存分支 PNG、运行参数 `run.json` 和逐图记录 `run.csv`。
3. [评分脚本](course/evaluate.py)先比对输入文件和解码后的 BGR 像素散列，然后复用[上游评分函数](evaluation/eval_paired.py)。PSNR 用 [0,1] RGB，SSIM 用 8 位 RGB、11×11 高斯窗、标准差 1.5。LPIPS 使用 `lpips==0.1.4` 的 AlexNet v0.1 和归一到 [−1,1] 的 RGB，取代原入口中的 pyiqa 调用。首次评分可能下载 AlexNet 权重。本次在本地 CPU 评分，使用 Python 3.12.3、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、NumPy 1.26.4 和 scikit-image 0.24.0。
4. 评价与汇总命令会更新 `course/results` 下的表格和示例。复制新运行记录以便[结果页生成器](course/dashboard.py)核对图像，原始 GPU 日志和截图仍是本报告的历史证据。[离线测试](course/test_course.py)检查规划、去重、超时、缓存条件和实际记录。日志中的 TimeoutError 是故意构造的断网用例。

## 6　Git 开发记录与结论

以作者提交 `013e013` 为基点创建 `course/mr-illuminate` 分支。公式注释、查新工具和推理扩展分别在 `6729662`、`f42081d`、`81caf1d` 提交。数据、模型以及全量推理输出留在版本库外。修改 `report.md` 后执行以下命令，将正文同步到首页，保留原作者说明，并核查变化。

```bash
python course/sync_home.py
git diff --check
git log --oneline 013e013..HEAD
git diff --stat 013e013..HEAD
```

在这 115 对低光图像上，调制与注入的复现结果接近论文表 1。课程扩展利用原实现中可验证的完整覆盖条件，减少了推理时间和显存分配。若改用批处理、局部注入或变化的输出投影，需要重新推导等价条件。下一步最有区分度的实验是单独测量缓存释放的贡献，并在不同分辨率下重复计时，检验收益是否稳定。

---

<a id="upstream"></a>

<!-- ORIGINAL-README -->

<div align="center">

<h2>MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior</h2>

<div>
    <a href='https://github.com/joshua-cho-story/' target='_blank'>Joshua Cho</a>&emsp;
    <a href='https://saraaghajanzadeh.github.io/' target='_blank'>Sara Aghajanzadeh</a>&emsp;
    <a href='https://zzhu.vision/' target='_blank'>Zhen Zhu</a>&emsp;
    <a href='http://luthuli.cs.uiuc.edu/~daf/' target='_blank'>D. A. Forsyth</a>
</div>
<div>
    University of Illinois Urbana-Champaign
</div>

<h4>
    <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Cho_MR._Illuminate_Zero-Shot_Low-Light_Image_Enhancement_with_Diffusion_Prior_CVPR_2026_paper.pdf" target="_blank">Paper</a>
    |
    <a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cho_MR._Illuminate_Zero-Shot_CVPR_2026_supplemental.pdf" target="_blank">Supplementary</a>
</h4>

</div>

<p align="center">
  <img src="assets/background.png" width="100%" alt="MR. Illuminate Banner">
</p>


## News

- **2026-08-10**: Code is released.

## Installation

Create the environment and install dependencies:

```bash
conda create -n MRIlluminate python=3.9
conda activate MRIlluminate
pip install -r requirements.txt
```


## Checkpoints

Download `main-epoch=00-step=7000.ckpt` from the QuadPrior checkpoint folder and place it at:

```text
vae-ckpt/main-epoch=00-step=7000.ckpt
```

The expected layout is:

```text
MR-Illuminate/
├── main.py
├── vae-ckpt/
│   ├── README.md
│   └── main-epoch=00-step=7000.ckpt
└── testset-small/
    ├── input/
    ├── input-scaled/
    ├── ours/
    └── gt/
```

## Quick Start

Run MR. Illuminate on the provided small test set:

```bash
python main.py --checkpoint_path vae-ckpt/main-epoch=00-step=7000.ckpt
```

By default, this reads images from:

```text
testset-small/input
```

and writes outputs to:

```text
output/output
output/input-scaled
```

`output/output` contains MR. Illuminate results. `output/input-scaled` contains the brightness-scaled input baseline used for comparison.

## Custom Inference

Use your own input directory and output locations:

```bash
python main.py \
  --checkpoint_path vae-ckpt/main-epoch=00-step=7000.ckpt \
  --img_dir_path /path/to/low_light_images \
  --save_dir /path/to/enhanced_outputs \
  --scaled_save_dir /path/to/scaled_inputs
```

Supported input formats are `.png`, `.jpg`, and `.jpeg`.


## Evaluation

Evaluation scripts are provided in `evaluation/`.

### Paired Evaluation

Use this for paired datasets with ground-truth images, such as LOL, LSRW, MIT-Adobe FiveK, or SID-style pairs:

```bash
python evaluation/eval_paired.py \
  --input_dir /path/to/enhanced_outputs \
  --ground_truth_dir /path/to/ground_truth \
  --device cuda
```

This reports PSNR, SSIM, and LPIPS. Filenames must match exactly between the input and ground-truth directories.

### Unpaired Evaluation

`evaluation/eval_unpaired.py` reports no-reference image-quality scores including ILNIQE and BRISQUE. Edit the `DATASETS` dictionary in the script to set each `method_dir` and `original_dir`.

```bash
python evaluation/eval_unpaired.py
```

`original_dir` is used for filename matching and resizing, not as paired ground truth.

### Noise Estimation

`evaluation/eval_noise_estimation.py` estimates noise levels for method outputs. Edit the `DATASETS` dictionary in the script before running:

```bash
python evaluation/eval_noise_estimation.py
```

### Auto White-Balance Evaluation

`evaluation/eval_awb.py` evaluates auto white-balance correction with Delta E, MAE, and MSE. Set `methods` and `gt_dir` in the script before running:

```bash
python evaluation/eval_awb.py
```

## Reproducing Paper Results

The paper evaluates MR. Illuminate on paired, unpaired, and auto white-balance benchmarks.

- **Paired LLIE**: LOL, LSRW, MIT-Adobe FiveK, SID.
- **Unpaired LLIE**: DICM, LIME, MEF, NPE, VV.
- **Auto white balance**: CUBE+.



## Acknowledgements

This repository builds on code and models from Stable Diffusion, Hugging Face Diffusers, PnP-diffusers, and QuadPrior. Code in `finetuned_vae/` and `ldm/` is sourced from the QuadPrior repository.


## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{Cho_2026_CVPR,
    author    = {Cho, Joshua and Aghajanzadeh, Sara and Zhu, Zhen and Forsyth, David},
    title     = {MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
    pages     = {8460--8470}
}
```
