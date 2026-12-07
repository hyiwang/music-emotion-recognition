# 基于MERT的音乐情感识别 - MERT自监督预训练

![](assets/mert.png)

**MERT 的使用流程：自监督预训练（Pre-training）→ 下游任务微调（Fine-tuning）→ 模型预测（Inference）**

> 当前默认下游流程改用官方 MERT 预训练权重做迁移学习。本文档描述保留的
> 本地自监督预训练后端；下游训练请显式传入 `--backbone local`。官方权重
> 流程见 [MERT-Transfer-Learning.md](MERT-Transfer-Learning.md)。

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

## Acoustic Teacher 和 Musical Teacher

仅仅让模型从音频上下文中学习，还不足以保证它充分理解音乐的声学细节和音高、谐波等音乐特征。

因此，MERT 设计了两个不同的学习目标：

- Acoustic Teacher（声学教师）：帮助模型学习声音本身的特征，例如音色、音质和声音纹理。
- Musical Teacher（音乐教师）：帮助模型学习音乐中的频率结构，例如音高、音符之间的频率关系以及谐波结构。

这两个 Teacher 主要用于模型的预训练阶段，为 Student Model（MERT 主模型）提供学习目标。MERT 在实际推理时，不需要经过 Acoustic Teacher 和 Musical Teacher。

![](assets/pretrain.png)

预训练完成：获得通用音乐特征提取模型

![](assets/inference.png)

### Acoustic Teacher

MERT 使用 RVQ-VAE 作为 Acoustic Teacher，为 Student 提供离散声学监督信号。RVQ-VAE（Residual Vector Quantized Variational Autoencoder，残差向量量化变分自编码器），是一种能够将连续数据压缩成离散编码，同时尽可能保留原始信息的神经网络模型。

1. 音频编码

   将输入音频送入教师模型的编码器（RVQ-VAE 中的 Encoder 网络），得到连续的潜在特征：\[ x \xrightarrow{\text{Encoder}} h \]

   这里的 \(h\) 是连续向量，包含音频的局部声学信息。

   EnCodec 的编码器可以概括为：

   \[ \boxed{ \text{Conv1D} \rightarrow \text{Residual Blocks} \rightarrow \text{Downsampling} \rightarrow \text{Latent Representation} } \]

   它反复使用卷积和残差模块，并通过下采样逐渐缩短时间维度。

2. 残差向量量化

   假设编码器输出一个向量：\[ h=[0.8,0.3,0.5] \]

   RVQ 使用多个 Codebook（学习得到） 逐级逼近这个向量，最终近似：\(h\approx q_1+q_2+\cdots+q_K\)

3. 生成离散 Token

   每一级 Codebook 都会选择一个索引。

   例如：\[ [128,35,276,91,\ldots] \]

   这些索引就是离散声学 Token，它们可以看作对局部音频内容的一种离散编码。

假设一段音频分成四个时间位置：\[ x_1,x_2,x_3,x_4 \]

Acoustic Teacher 为它们生成：\[ y_1,y_2,y_3,y_4 \]，其中：\[ y_i=RVQ(x_i) \]

同时，MERT Student 对部分音频特征进行 Masking，输入 Transformer Encoder，得到：\[ z_1,z_2,z_3,z_4 \]

假设第 2、3 个位置被 Mask，Acoustic MLM 预测被 Mask 时间位置对应的离散编码：\[ \hat y_2,\hat y_3 \]

再与教师提供的真实标签比较：\[y_2,  y_3 \]

通过 Acoustic MLM 损失，Student 不断调整自身参数，使预测结果接近教师提供的声学 Token。

因此，MERT 学到的不只是相邻时间位置之间的关系，还包括声音的局部声学特征。

### Musical Teacher

MERT 引入 Musical Teacher，使用 CQT（Constant-Q Transform，恒定 Q 变换）提供连续的音乐特征监督。

CQT 是一种时频分析方法，作用与 STFT 类似，都是将音频转换到时频表示。

但两者在频率分辨率的安排上有所不同。

| 对比       | STFT                       | CQT                                |
| ---------- | -------------------------- | ---------------------------------- |
| 频率间隔   | 通常是固定的 Hz 间隔       | 通常是固定的对数间隔               |
| 频率分辨率 | 各频段的绝对频率分辨率相同 | 低频分辨率更高，高频分辨率相对较低 |
| 适用特点   | 通用时频分析               | 音乐音高分析                       |

CQT 的频率中心通常按照等比例关系排列：\[ f_k=f_{\min}\cdot 2^{k/B} \]

其中：

- \(f_{\min}\)：最低分析频率。
- \(k\)：频率 bin 的索引。
- \(B\)：每个八度划分的频率 bin 数量。

Musical Teacher 对原始音频进行 CQT 变换，得到连续的时频特征：\[ x \xrightarrow{CQT} C \]

例如：\[ C\in\mathbb{R}^{T\times F} \]

其中：

- \(T\)：时间帧数。
- \(F\)：频率 bin 数量。
- \(C_{t,f}\)：时间 \(t\)、频率 bin \(f\) 对应的 CQT 特征。

![](assets/cq_spec.jpg)

**Musical MLM 如何利用 CQT？**

Student Model 经过 Transformer Encoder 后得到：\[ Z\in\mathbb{R}^{T'\times D} \]

然后通过一个预测头（Linear），将上下文表示映射为 CQT 特征：\[ \hat C=g(Z) \]

其中 \(g\) 是训练时的预测映射。

对于被 Mask 的时间位置，模型预测对应的 CQT 特征：\[ \hat C_t \]

然后与 Musical Teacher 生成的真实 CQT 目标比较：\[ C_t \]

通过重建损失，让模型的预测尽量接近目标。

例如使用均方误差：\[ \mathcal L_{CQT} = \frac{1}{N}\sum_t \left\|\hat C_t-C_t\right\|_2^2 \]

## 本项目实现

预训练代码位于 `pretrain.py`，模型与教师分别位于 `model.py`、`teachers.py`。

### 模型配置

- 16 kHz 单声道原始波形，随机截取 5 秒；
- 7 层 Conv1D，总下采样倍率 320，输出约 250 个 50 Hz token；
- 512 维卷积特征投影到 768 维；
- 12 层 Pre-LN Transformer，12 个注意力头，FFN 维度 3072；
- 卷积相对位置编码与 attention relaxation（logits scale 为 0.1）；
- 每个样本随机遮蔽 2 段、每段 10 个连续 token；
- 双目标损失：8 个 RVQ 码本交叉熵 + 84 bin CQT 的 MSE，权重均为 1；
- 预训练不启用 SpecAugment，而使用论文附录中的 in-batch mixup，概率 0.5。

默认模型约 96M 参数。训练使用 AdamW，学习率 `3e-4`，权重衰减 `0.05`，
5% warmup 后余弦衰减；有效 batch size 为 32（batch 8 x 梯度累积 4）。
GPU 默认开启 Transformer 梯度检查点，以适配单张消费级显卡。
每个 epoch 只记录训练损失，不额外运行验证集，checkpoint 默认每 500 个
优化步保存一次。

### 教师选择

论文正式模型使用预训练 EnCodec 作为声学教师。为了让仓库在没有额外模型
权重时也能直接训练，本项目默认先在同一训练音频上拟合 8 层 RVQ-KMeans
声学教师（每个码本 256 个码字），然后冻结它生成离散 token。这是论文中
声学教师路线的本地轻量版本，不依赖情感标签或外部网络。

如果需要严格使用 EnCodec RVQ-VAE，可安装 `encodec` 后切换教师：

```powershell
pip install encodec
python pretrain.py --acoustic-teacher encodec --encodec-model encodec_24khz
```

音乐教师使用 STFT + 恒定 Q 三角滤波器组，覆盖 32.7 Hz 起、每个八度
12 个频点，共 84 个 CQT bin；输出经过 `log1p` 压缩。

### 运行顺序

```powershell
# 1. MERT 自监督预训练
python pretrain.py --epochs 50 --batch-size 8

# 2. 断点恢复
python pretrain.py --epochs 50 --resume models/mert_pretraining_last.pt

# 3. 使用本地 MERT 主干做 DEAM 情感回归微调
python train.py --backbone local --pretrained models/mert_pretrained.pt `
  --epochs 20 --batch-size 2 --eval-every 5

# 4. 单曲预测
python predict.py --audio_path data/DEAM/audio/10.mp3
```

预训练输出：

- `models/rvq_teacher.pt`：拟合后的冻结声学教师；
- `models/mert_pretraining_last.pt`：模型、优化器、调度器和 AMP scaler 的恢复点；
- `models/mert_pretrained.pt`：供下游微调加载的 MERT 主干；
- `models/mert_emotion.pth`：DEAM 情感回归模型。
