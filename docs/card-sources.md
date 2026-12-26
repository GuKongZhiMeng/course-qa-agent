# 知识卡片概念出处

本说明对应 `data/cards.json` 中的 16 张卡片。卡片正文由组员根据课程内容用自己的话概括，不是 PPT 原文。课件页码按工作区提供的《大模型技术基础》PDF 的页序号（从 1 开始）标注；论文链接用于延伸核对。

使用到的课件：第 7 次课《Transformer》、第 8 次课《Graph Neural Networks》、第 10 次课《Generative Adversarial Networks》、第 11 次课《Pre-trained Models》。

| 卡片 | 概念 | 课件依据 | 补充出处 |
| --- | --- | --- | --- |
| C01 | BPE 的合并规则 | 第 11 次课 pp. 8–10（Byte-pair Encoding）、p. 38（GPT 使用 BPE） | Sennrich et al. (2016), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) |
| C02 | 因果注意力掩码 | 第 7 次课 pp. 43–44（Causal attention mask） | Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) §3.1 |
| C03 | GCN 与过平滑 | 第 8 次课 p. 46（Oversmoothing）、p. 30（层数增加与邻域扩大） | Li et al. (2018), [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://arxiv.org/abs/1801.07606) |
| C04 | GAN 中判别器与生成器 | 第 10 次课 pp. 6–11、pp. 18–20 | Goodfellow et al. (2014), [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) §3 |
| C05 | 邻接矩阵与自环 | 第 8 次课 p. 27（更新时结合节点自身表示）、p. 38（归一化邻接矩阵） | Kipf & Welling (2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) §2.2 的 Â=A+I |
| C06 | 度矩阵与对称归一化 | 第 8 次课 p. 38（Normalized adjacency）、pp. 42–43（结构决定的归一化权重） | Kipf & Welling (2017) §2.2；Hamilton et al. (2017) §3 |
| C07 | GCN 与 GraphSAGE 的邻域聚合 | 第 8 次课 p. 30（sum/mean/max 聚合）、pp. 40–41（GraphSAGE） | Hamilton et al. (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) §3.3 |
| C08 | Dirichlet 能量与过平滑 | 第 8 次课 p. 46（节点表示趋同的过平滑） | Cai & Wang (2020), [A Note on Over-Smoothing for Graph Neural Networks](https://arxiv.org/abs/2006.13318)；Oono & Suzuki (2020), [Graph Neural Networks Exponentially Lose Expressive Power for Node Classification](https://arxiv.org/abs/1905.10947) |
| C09 | 缩放点积注意力 | 第 7 次课 pp. 21–24（缩放、softmax、多头） | Vaswani et al. (2017) §3.2.1 |
| C10 | RoPE 旋转位置编码 | 第 7 次课 pp. 30–34（位置表示的必要性） | Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) |
| C11 | Transformer 块的残差与层归一化 | 第 7 次课 pp. 36–38（残差连接、LayerNorm、Add & Norm） | He et al. (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)；Ba et al. (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450) |
| C12 | Lab5 滑动窗口演示配置 | **自拟演示配置，不来自课件**：窗口长度 32、步长 16 为组内约定 | 滑动窗口注意力的背景见 Beltagy et al. (2020), [Longformer](https://arxiv.org/abs/2004.05150) §3.1；Jiang et al. (2023), [Mistral 7B](https://arxiv.org/abs/2310.06825) §3 |
| C13 | 生成器与判别器的交替更新 | 第 10 次课 pp. 19–20（分别训练判别器与生成器、Training balance） | Goodfellow et al. (2014) §3, Algorithm 1 |
| C14 | 潜空间插值与潜变量 | 第 10 次课 p. 38（Interpolation in Latent Space） | Goodfellow et al. (2014)；Radford et al. (2016), [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434) |
| C15 | 生成样本多样性与模式崩塌 | 第 10 次课 pp. 21–23（Mode Collapse）、p. 43（Fidelity / Diversity） | Goodfellow et al. (2014)；Arjovsky & Bottou (2017), [Towards Principled Methods for Training Generative Adversarial Networks](https://arxiv.org/abs/1701.04862) |
| C16 | 生成器的非饱和损失 | 第 10 次课 p. 20（生成器训练：假样本标签设为 real） | Goodfellow et al. (2014) §3 的 non-saturating game 与 Algorithm 1 |

## 说明

- C01–C04 的标题和正文保持仓库原样；只补充了同义检索词，并把原有 `keywords` 保留在各卡开头。
- C05–C16 是新增卡片；编号 C05–C16 唯一且连续，字段均为 `id`、`title`、`keywords`、`text`。
- C12 的“窗口长度 32、步长 16”是给多步示例用的自拟参数。4 个完整窗口的处理量应先把 4 与 32 相乘（重复部分计入，共 128），而不是统计去重后的 token 数；检索时先命中 C12，再调用计算器。
- C01–C04 的 `text` 保留原有表述，其余新卡正文为原创概括；公式、例子也是自写，未照录课件。
