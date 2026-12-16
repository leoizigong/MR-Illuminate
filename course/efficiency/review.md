# 相关工作与反例检索

DDIM 反演后按时间步逆序消费上采样块的输出投影，计算不满足条件时回到原注入路径，验证免重算的损失与时间界限。

检索时间（UTC） 2026-12-16T13:21:19.629343+00:00。去重保留 110 条。arXiv 检查标题及摘要，Crossref 只检查标题。匹配词用于安排精读顺序，不能判定技术等同。

## 检索轨迹

|轮次|查询|选取理由|原始返回或错误|新增|
|---|---|---|---|---|
|1|diffusion models + feature injection|核对主问题|{'arXiv': 12, 'Crossref': 12}|23|
|2|diffusion models + self attention injection|核对主问题|{'arXiv': 2, 'Crossref': 12}|11|
|3|diffusion models + attention caching|核对主问题|{'arXiv': 3, 'Crossref': 12}|9|
|4|diffusion models + lossless acceleration|核对主问题|{'arXiv': 5, 'Crossref': 12}|14|
|5|diffusion models + DDIM inversion|核对主问题|{'arXiv': 12, 'Crossref': 12}|17|
|6|diffusion models + redundant computation|核对主问题|{'arXiv': 12, 'Crossref': 12}|15|
|7|diffusion models + output projection|补查投影缓存，已有 4 条|{'arXiv': 4, 'Crossref': 12}|11|
|8|diffusion editing + output projection|补查投影缓存，已有 4 条|{'arXiv': 0, 'Crossref': 12}|0|
|9|diffusion inversion + output projection|补查投影缓存，已有 4 条|{'arXiv': 0, 'Crossref': 12}|0|
|10|low light image enhancement + output projection|补查投影缓存，已有 4 条|{'arXiv': 0, 'Crossref': 12}|10|

## 按证据缺口补查

- 反演命中 18 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22diffusion+models%22+%22DDIM+inversion%22)
- 跨阶段注入命中 14 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22diffusion+models%22+%22feature+injection%22)
- 免计算命中 9 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22diffusion+models%22+%22skip+attention%22)
- 投影缓存命中 4 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22diffusion+models%22+%22output+projection%22)
- 无损核对命中 8 条。[继续核查专利全文与权利要求](https://patents.google.com/?q=%22diffusion+models%22+%22lossless%22)

## 需优先复核的文献

按特征组命中数降序排列，同分优先显示较新记录。完整记录见同目录 JSON。

- [TINA: Text-Free Inversion Attack for Unlearned Text-to-Image Diffusion Models](https://arxiv.org/abs/2603.17828v1) · 2026 · 反演（DDIM inversion/inversion）、免计算（bypass）
- [SteeringDiffusion: A Bottlenecked Activation Control Interface for Diffusion Models](https://arxiv.org/abs/2605.01653v1) · 2026 · 反演（DDIM inversion/inversion）、无损核对（exact）
- [OmniCache: Multidimensional Hierarchical Feature Caching For Diffusion Models](https://arxiv.org/abs/2607.23844v1) · 2026 · 免计算（redundant computation）、投影缓存（feature caching/feature reuse）
- [SceneTextStylizer: A Training-Free Scene Text Style Transfer Framework with Diffusion Model](https://arxiv.org/abs/2510.10910v1) · 2025 · 反演（inversion）、跨阶段注入（feature injection）
- [From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers](https://arxiv.org/abs/2503.06923v2) · 2025 · 投影缓存（feature caching）、无损核对（lossless）
- [Real-World Image Variation by Aligning Diffusion Inversion Chain](https://arxiv.org/abs/2305.18729v3) · 2023 · 反演（inversion）、跨阶段注入（self attention injection/attention injection）
- [Orthogonal feature injection and multimodal conditioning for structure-preserving image editing in diffusion models](https://doi.org/10.1016/j.sigpro.2026.110756) · 2026 · 跨阶段注入（feature injection）
- [LinCa: Accelerating Diffusion Models via Learnable Decomposed Feature Caching](https://doi.org/10.1007/978-3-032-37553-7_26) · 2026 · 投影缓存（feature caching）
- [Efficient Concept Unlearning in Latent Diffusion Models via Feature Caching](https://doi.org/10.1007/978-3-032-31920-3_37) · 2026 · 投影缓存（feature caching）
- [OTCache: Optimal Transport for Geometry-Aware Caching in Diffusion Models](https://doi.org/10.1007/978-3-032-37467-7_18) · 2026 · 免计算（redundant computation）
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036v2) · 2026 · 无损核对（lossless）
- [Dynamic Video Generation: Shaping Video Generation Across Time and Space](https://arxiv.org/abs/2605.21042v2) · 2026 · 无损核对（lossless）
- [Stylistic Attribute Control in Latent Diffusion Models](https://arxiv.org/abs/2605.02583v1) · 2026 · 反演（DDIM inversion/inversion）
- [Better Inversion of Diffusion Models for Generative Steganography](https://doi.org/10.1145/3785353.3815088) · 2026 · 反演（inversion）
- [Chain-of-Trajectories: Unlocking the Intrinsic Generative Optimality of Diffusion Models via Graph-Theoretic Planning](https://arxiv.org/abs/2603.14704v1) · 2026 · 免计算（redundant computation）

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

先读《TINA: Text-Free Inversion Attack for Unlearned Text-to-Image Diffusion Models》。逐项查正文和相关专利，重点看跨阶段注入、投影缓存、无损核对。
检索范围有限。未命中可能源于同义表达、索引缺失或查询失败，不能证明首创或可获专利。
