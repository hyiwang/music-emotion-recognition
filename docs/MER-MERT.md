# 基于MERT的音乐情感识别

![](assets/mert.png)

## 1D Convolution Feature Extractor

在 MERT 的标准输入流程中，原始音频不需要先转换成频谱，而是直接输入 1D Convolution Feature Extractor。1D CNN 可以通过学习一组可训练的卷积核，直接对原始波形进行类似滤波器组的分析，从而逐渐获得对不同频率成分、局部音色和声学模式的感知能力。

- Raw Audio (B,1,160000): Batch × Channel × Samples
- 多层Conv1D: 局部特征提取 + 时间下采样
- Feature Sequence (B,512,499): 这里 512 就是最后一层 Conv1d 的输出通道数，即最后一层使用了 512 个不同的卷积核
- Transpose (B,499,512): Batch × Time × Embedding
  - `nn.Conv1d` 默认输出格式：(B, Channels, Length)
  - 对于 Transformer，通常希望输入的格式是：(B, Sequence Length, Embedding Dimension)
  - 所以 Transpose 是为了调整张量的维度顺序，而 Embedding 表示每个时间位置对应的特征向量
- Feature Projection (B, 499, 768): 将 CNN 提取的特征向量映射到 Transformer 所需要的特征维度，最常见的实现方式是一个 Linear Layer（512, 768）

## Masked Audio Features

假设经过 Feature Extractor、Transpose 和 Feature Projection 后，得到：

\[ X\in\mathbb{R}^{B\times T\times D} \]

其中：

- \(B\)：Batch Size
- \(T\)：时间步数量
- \(D\)：每个时间步的特征维度

例如：

\[ X\in\mathbb{R}^{2\times 499\times 768} \]

这意味着：

- 一共有 2 段音频；
- 每段音频被转换成 499 个时间位置的特征向量；
- 每个特征向量有 768 维。

这里的 Mask 以某个时间点的特征向量为粒度，随机 Masking 连续时间段。随机改变 Mask 位置，能迫使模型在不同情况下学习音频上下文，提升表示的泛化能力。

Masking 主要用于训练阶段，正常使用模型进行音乐特征提取或预测时，不再进行随机 Masking。

MERT 中的 Masking 不是简单地将特征向量置为全 0，而是用一个可学习的向量（Mask Embedding）替换它。

## Transformer Encoder

Transformer Encoder 在 MERT 中的核心任务：让每个时间位置的音频特征，不再只包含局部 CNN 提取的声学信息，还能够融合整段音频中其他时间位置的信息。

输入处理部分：

- Input X：(B, 499, 768)

- Positional Conv：提取相对位置信息，因为 Self-Attention 本身并不天然知道这些向量的时间顺序。Positional Conv 会沿着时间维度进行一维卷积，它学习的是一种基于相对邻近关系的模式，而不是给每个绝对时间位置分配一个独立的向量。

  先通过卷积位置编码得到位置信息，再经过 GELU，随后与输入特征相加，最后进行 LayerNorm（对每个时间位置上的特征向量独立进行归一化，有可学习参数）：

  \[ P=\operatorname{GELU}(\operatorname{Conv}(X)) \]

  \[ X_{\text{pos}}=\operatorname{LayerNorm}(X+P) \]

  形状仍然是：\[ X_{\text{pos}}\in\mathbb{R}^{2\times499\times768} \]

一个典型的 Transformer Encoder Layer 主要由以下部分组成：

- Multi-Head Self-Attention

  一次 Attention 运算：

  - 生成 Query、Key、Value：

    Self-Attention 首先通过三个不同的线性变换（通过学习得到），得到：\[ Q=XW_Q \]，\[ K=XW_K \]，\[ V=XW_V \]

    其中：

    - Query（Q）：当前时间位置想寻找什么信息。
    - Key（K）：每个时间位置提供什么信息，供其他位置匹配。
    - Value（V）：每个时间位置实际提供的特征内容。

  - 计算注意力分数：

    使用 Query 和 Key 计算不同时间位置之间的相关程度：\[ S=\frac{QK^T}{\sqrt{d_k}} \]

    其中 \(d_k\) 是每个注意力头中 Key 的维度。

    对于一段音频：\[ Q\in\mathbb{R}^{499\times768} \]，\[ K^T\in\mathbb{R}^{768\times499} \]

    因此：\[ S\in\mathbb{R}^{499\times499} \]

    这意味着 499 个时间位置中的每一个位置，都可以计算全部 499 个位置的注意力分数。

  - Softmax 把分数转换成注意力权重：

    \[ A=\operatorname{Softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) \]

    这样，每一行的权重之和为 1。

  - 对 Value 加权求和：

    \[ z_i=\sum_{j=1}^{499} A_{ij}v_j \]

    其中：

    - \(A_{ij}\)：第 \(i\) 个位置对第 \(j\) 个位置的注意力权重；
    - \(v_j\)：第 \(j\) 个位置提供的特征；
    - \(z_i\)：融合其他时间位置信息之后，第 \(i\) 个位置的新特征。

    原本每个时间位置主要包含自己的局部音频特征，现在它可以根据注意力权重，融合整段音频其他位置的信息。

  Multi-Head：Transformer 通常不会只使用一个注意力机制，而是使用多个注意力头。不同的注意力头可以学习不同的特征关联模式。例如，在音乐理解任务中，可以把它们想象成：

  - 某个 Head 更关注相邻时间位置的声学变化；
  - 某个 Head 更关注较远时间位置的相似片段；
  - 某个 Head 更关注节奏或重复结构；

  假设我们使用 12 个注意力头，并且总特征维度是 768（12*64）。

  那么，每个注意力头负责处理 64 维的 Query、Key 和 Value。

  - 输入 X：(2, 499, 768)
  - 线性变换并拆分为 12 个 Head：(2, 499, 12, 64)
  - 每个 Head 独立进行 Attention 运算：(2, 499, 12, 64)
  - Concat 后输出：(2, 499, 768)

- Add & Layer Normalization（残差连接与层归一化）

  经过 Multi-Head Self-Attention 后，得到：\[ Z\in\mathbb{R}^{2\times499\times768} \]

  - 残差连接：把 Attention 的输出和原始输入相加：\[ Y=X+\operatorname{MHA}(X) \]

    可以理解为：\[ \text{新特征} = \text{原始特征} + \text{上下文信息} \]

  - 层归一化：对每个时间位置的特征进行归一化处理，使网络训练更加稳定。

- Feed Forward Network：典型的 FFN 由两个 Linear Layer 和一个激活函数组成：\[ \operatorname{FFN}(x) = W_2\operatorname{GELU}(W_1x+b_1)+b_2 \]

  假设：输入维度 768；中间层维度 3072；输出维度 768。

- Add & Layer Normalization

- Output：(B, 499, 768)

MERT 会把多个 Encoder Layer 堆叠起来，以 MERT-v1-95M 为例：

- Transformer Encoder Layer 数量：12
- Hidden Dimension：768

## Contextual Representation

经过 12 个 Transformer Encoder Layer 后，得到：\[ H\in\mathbb{R}^{2\times499\times768} \]

形状没有改变，但含义发生了变化。

之前：\[ x_i=\text{第 }i\text{ 个位置的局部音频特征} \]

现在：\[ h_i=\text{第 }i\text{ 个位置融合上下文后的特征} \]