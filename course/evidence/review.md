# 相关工作与反例检索

对低照增强反演阶段和采样阶段的同时间步、同层自注意力，检查输出全量替换条件，按需跳过采样时即将被覆盖的注意力计算，以逐像素等价作为验收条件。

检索时间（UTC） 2026-12-16T13:20:29.943478+00:00。去重保留 97 条。arXiv 检查标题及摘要，Crossref 只检查标题。匹配词用于安排精读顺序，不能判定技术等同。

## 检索轨迹

|轮次|查询|选取理由|原始返回或错误|新增|
|---|---|---|---|---|
|1|low light image enhancement + diffusion|核对主问题|{'arXiv': 12, 'Crossref': 12}|19|
|2|low light image enhancement + DDIM inversion|核对主问题|{'arXiv': 0, 'Crossref': 12}|10|
|3|low light image enhancement + attention injection|核对主问题|{'arXiv': 0, 'Crossref': 12}|10|
|4|low light image enhancement + color constancy|核对主问题|{'arXiv': 2, 'Crossref': 12}|9|
|5|low light image enhancement + AdaIN|核对主问题|{'arXiv': 0, 'Crossref': 12}|1|
|6|diffusion models + attention injection|补查注意力替换，已有 0 条|{'arXiv': 12, 'Crossref': 12}|20|
|7|low light image enhancement + feature caching|补查缓存，已有 0 条|{'arXiv': 0, 'Crossref': 12}|10|
|8|diffusion models + feature caching|补查缓存，已有 0 条|{'arXiv': 12, 'Crossref': 12}|16|
|9|low light image enhancement + lossless|补查等价性，已有 3 条|{'arXiv': 1, 'Crossref': 12}|2|

## 按证据缺口补查

- 反演命中 6 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22low+light+image+enhancement%22+%22DDIM+inversion%22)
- 注意力替换命中 10 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22low+light+image+enhancement%22+%22attention+injection%22)
- 缓存命中 12 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22low+light+image+enhancement%22+%22feature+caching%22)
- 跳算命中 9 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22low+light+image+enhancement%22+%22skip+computation%22)
- 等价性命中 4 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22low+light+image+enhancement%22+%22lossless%22)

## 需优先复核的文献

按特征组命中数降序排列，同分优先显示较新记录。完整记录见同目录 JSON。

- [LinCa: Accelerating Diffusion Models via Learnable Decomposed Feature Caching](https://arxiv.org/abs/2608.17973v1) · 2026 · 缓存（feature caching）、跳算（acceleration）、等价性（lossless）
- [DisCa: Accelerating Video Diffusion Transformers with Distillation-Compatible Learnable Feature Caching](https://arxiv.org/abs/2602.05449v3) · 2026 · 缓存（feature caching）、跳算（acceleration）、等价性（lossless）
- [From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers](https://arxiv.org/abs/2503.06923v2) · 2025 · 缓存（feature caching）、跳算（acceleration）、等价性（lossless）
- [Fast Cross-Domain Image Composition via One-Step Inversion](https://arxiv.org/abs/2612.17929v1) · 2026 · 反演（inversion）、注意力替换（attention injection）
- [LearniBridge: Learnable Calibration of Feature Caching for Diffusion Models Acceleration](https://arxiv.org/abs/2606.26778v1) · 2026 · 缓存（feature caching）、跳算（acceleration）
- [OmniCache: Multidimensional Hierarchical Feature Caching For Diffusion Models](https://arxiv.org/abs/2607.23844v1) · 2026 · 缓存（feature caching/reuse）、跳算（redundant computation）
- [LESA: Learnable Stage-Aware Predictors for Diffusion Model Acceleration](https://arxiv.org/abs/2602.20497v3) · 2026 · 缓存（feature caching）、跳算（acceleration）
- [Compute Only 16 Tokens in One Timestep: Accelerating Diffusion Transformers with Cluster-Driven Feature Caching](https://arxiv.org/abs/2509.10312v1) · 2025 · 缓存（feature caching）、跳算（acceleration）
- [FreqCa: Accelerating Diffusion Models via Frequency-Aware Caching](https://arxiv.org/abs/2510.08669v1) · 2025 · 缓存（feature caching）、跳算（skipping）
- [Model Reveals What to Cache: Profiling-Based Feature Reuse for Video Diffusion Models](https://arxiv.org/abs/2504.03140v2) · 2025 · 缓存（feature caching/reuse）、跳算（acceleration）
- [Real-World Image Variation by Aligning Diffusion Inversion Chain](https://arxiv.org/abs/2305.18729v3) · 2023 · 反演（inversion）、注意力替换（attention injection/self attention injection）
- [VFace: A Training-Free Approach for Diffusion-Based Video Face Swapping](https://arxiv.org/abs/2602.07835v2) · 2026 · 注意力替换（attention injection）
- [MotifFlow: Training-Free, Self-Contained Style Transfer from Color to Motif in Rectified Flow Transformers](https://arxiv.org/abs/2611.33371v2) · 2026 · 注意力替换（attention injection）
- [Accelerating Frequency Domain Diffusion Models with Error-Feedback Event-Driven Caching](https://arxiv.org/abs/2604.22901v2) · 2026 · 缓存（feature caching）
- [ReCache: Learning Budget-Aware Caching Schedules for Diffusion Models via REINFORCE](https://arxiv.org/abs/2606.06060v1) · 2026 · 缓存（feature caching/reuse）

## 人工整理的对照材料

以下条目单独维护，含网页检索的专利，不计入自动检索数。

- 原项目 [MR. Illuminate · CVPR 2026](https://github.com/joshua-cho-story/MR-Illuminate/blob/013e013e0ab2112dfa5d43f2dc87d34aee4ee328/main_utils.py#L155-L174)。上采样块的采样自注意力在合头后被已存结果覆盖，反演缓存和注意力替换均已有实现。 本次从被覆盖的写入反向追踪，省掉不影响最终值的运算。
- 论文 [Plug-and-Play Diffusion Features for Text-Driven Image-to-Image Translation](https://openaccess.thecvf.com/content/CVPR2023/html/Tumanyan_Plug-and-Play_Diffusion_Features_for_Text-Driven_Image-to-Image_Translation_CVPR_2023_paper.html)。通过注入扩散特征和自注意力信息保持空间布局。 不能把特征注入本身当作创新。
- 论文 [Real-World Image Variation by Aligning Diffusion Inversion Chain](https://arxiv.org/abs/2305.18729)。RIVAL 结合反演链、跨图像自注意力注入与逐步分布对齐。 跨图注入不一定完整覆盖采样结果，不能普遍省略采样注意力。
- 论文 [DiTFastAttn: Attention Compression for Diffusion Transformer Models](https://arxiv.org/abs/2406.08552)。利用邻近时间步相似性和空间局部性等冗余压缩注意力。 本项目配对同一时间步反演与采样，不对相邻时间步作近似。
- 预印本 [FeatFix: Reuse What You Verify through Local Exact-Feature Correction for Faster Cached Diffusion Inference](https://arxiv.org/abs/2607.27842)。重新利用验证时已有的精确特征修正局部预测。 精确特征复用已有先例。这里判定当前计算必被完全覆盖，且无额外验证前向。
- 专利 [CN118536554B](https://patents.google.com/patent/CN118536554B/zh)。利用窗口注意力和全注意力之间的残差进行加速。 本实验不引入窗口近似，也不缓存两种注意力之间的残差。
- 专利 [US20260111733A1](https://patents.google.com/patent/US20260111733A1/en)。按校准阶段的逐层误差决定缓存位置与时间。 本实验由单样本覆盖语义决定复用资格，无需阈值拟合。

## 下一步

先读《LinCa: Accelerating Diffusion Models via Learnable Decomposed Feature Caching》。逐项查正文和相关专利，重点看反演、注意力替换。
检索范围有限。未命中可能源于同义表达、索引缺失或查询失败，不能证明首创或可获专利。
