# T2C-ReID 完整设计文档

## 1. 项目定位

T2C-ReID 面向 Image-to-Image 行人重识别。检索输入始终是 query 图像和
gallery 图像，不使用自然语言 caption，不做 Text-to-Image 检索，也不使用
CUHK-PEDES 等 Text-ReID 数据集。

项目名称为 T2C-ReID，Python 包名为 `t2c_reid`。模型基座固定为：

```text
google/siglip2-so400m-patch14-384
```

旧 OpenAI CLIP backend、CLI 参数和 checkpoint 不再兼容。

## 2. 最终检索特征

模型保留图像流和 prompt 文本流：

```text
f_v_raw = SigLIP2_ImageEncoder(image)
f_v     = normalize(FeatureHead(f_v_raw))   # Identity or BNNeck, then L2
f_t     = normalize(SigLIP2_TextEncoder(prompt))
f       = normalize(f_v + beta * f_t)
```

融合前图像与文本均做 L2 归一化，`beta` 不随特征范数变化。Triplet 的距离计算与
困难样本选择必须禁用 autocast 并使用 FP32。PK 采样初始化时检查每个训练身份
至少有 `num_instances` 张图片，不足时明确报错，不允许静默丢弃身份。
`camera_balanced_sampling=true` 时，每个身份的 K 张图按打乱后的摄像头顺序轮流抽取
（摄像头内无放回，耗尽后由其余摄像头补足），保证多摄像头身份在每个 micro-batch 内都
提供跨摄像头正样本；对 PRCC 即同时包含 A/B 同衣与 C 换衣图像。默认关闭。

推理只允许身份无关 prompt：

```text
training prompt  = global + camera + identity
inference prompt = global + camera
```

`identity prompt` 只能参与训练对齐和训练身份 anchor 构造，禁止进入 query / gallery
特征。`image_only` 模式返回归一化 `FeatureHead(f_v_raw)`；`fused` 模式返回上述融合
特征。Stage-1 和 Stage-2 alignment、triplet 仍使用归一化或未归一化的视觉 raw feature，
具体见损失章节。

## 3. 模块边界

```text
path + person/camera metadata
  -> Rust batch decoder/augmenter (default) or torchvision reference backend
  -> normalized contiguous BCHW float32 tensor
  -> pinned host memory + non-blocking CUDA transfer
  -> fixed SigLIP 2 vision_model + positional interpolation
  -> f_v_raw
  -> feature head (Identity or BNNeck)
  -> normalize -> f_v

PromptBank
  -> checkpoint-native fixed-length token sequence
  -> bidirectional text encoder + text_model.head
  -> f_t

f_v + beta * f_t
  -> normalize
  -> retrieval

f_v_raw -> alignment / triplet losses
FeatureHead(f_v_raw) -> ID loss
```

主要实现文件：

- `siglip2_backbone.py`：固定 BCHW 视觉/SIE adapter、文本 prompt 注入和格式校验。
- `prompts.py`：global、camera、training identity prompt bank。
- `model.py`：`T2CReIDModel` 的 Stage-1、Stage-2 和推理路径。
- `ortho.py`：SigLIP 2 分组文本干扰先验 $B_0$、FP32 Cholesky 正交化与闭式特征谱分解（`spectral_top_eigenvectors`、`build_nuisance_prior_covariance`、`compute_spectral_covariances_from_features`）、轻量 Basis Maker、`OrthoStrengthSchedule` 与独立原始视觉原型库 `RawVisualPrototypeBank`。
- `losses.py`：监督式 SigLIP、全身份 anchor SigLIP、batch-hard triplet。
- `training.py`：两阶段 loss 组合。
- `configuration.py` / `configs/`：Hydra structured schema、默认 recipe 和 dataset config group。
- `jobs/siglip2_reid.py`：数据、模型、冻结、优化器、precision、缓存和验证。
- `precision.py`：precision 解析、autocast、GradScaler 和 optimizer step。
- `datasets.py` / `transforms.py`：Python reference dataset、共享变换配置、Rust batch collator。
- `native.py` / `rust/src/`：原生 ABI、自带 JPEG/PNG 数据管线、指标聚合和稀疏 rerank。
- `evaluation.py`：Torch 分块矩阵计算、Python reference 和 Rust backend 调度。
- `loops.py` / `scripts/train.py`：epoch、checkpoint、resume、W&B 回调。

不存在旧 `clip_backbone.py`、`jobs/clip_reid.py` 或兼容 alias。

## 4. SigLIP 2 视觉边界

### 4.1 输入尺寸

默认 ReID 输入为：

```text
height = 392
width  = 196
patch  = 14
spatial shape = 28 x 14
patch count = 392
```

该尺寸保持 2:1 行人比例，并确保两个维度都能被 patch14 整除。启动阶段必须校验：

1. 高宽均为正数。
2. 默认 `392x196` 高宽都能被 patch14 整除；固定 `SiglipModel` 也允许官方
   `384x384` valid-stride Conv2d 的 floor 语义。
3. patch 数不超过模型位置 embedding 的实际行数。
4. 位置 embedding 数为完全平方数，保证非方形 ReID 网格可从预训练方形网格插值。
5. 默认固定 checkpoint 的 processor 预训练尺寸、模型 `image_size`、视觉 embedding
   和 patch budget 一致。

`google/siglip2-so400m-patch14-384` 虽然是 SigLIP 2 权重，但 Hugging Face Hub
将其固定分辨率格式注册为 `model_type=siglip`。因此必须使用 `AutoModel` 按 checkpoint
配置加载；强制使用 `Siglip2Model.from_pretrained` 会错误地产生默认 256 patch budget，
且权重结构不受支持。训练 builder 对模型 ID 使用硬 allowlist，任何其他固定或 NaFlex
checkpoint 都在下载前失败。

### 4.2 图像增强

训练增强保留：

- horizontal flip；
- color jitter（`color_jitter` 可配置，默认 `(0.2, 0.2, 0.2, 0.05)`）；
- color jitter 之后按 `grayscale_prob` 概率转灰度（默认 `0.0` 关闭；Rust 仅在启用时
  消耗随机数，关闭时逐图随机序列与旧版本一致）；
- resize 后 pad + random crop；
- 可选躯干局部颜色/灰度增强（`clothes_color_jitter`、`clothes_grayscale_prob`、`clothes_color_y_range`，默认关闭且不消耗随机数；启用时在 crop 后、normalization 前仅修改 `[y_start, y_end)` 行，头部与脚部像素逐比特不变）；
- normalization 后 random erasing（`erase_prob`、`erase_scale`、`erase_ratio` 与垂直区间 `erase_y_range` 可配置；默认 `[0.0, 1.0]` 保持旧随机序列，`NATIVE_ABI_VERSION=4`）。

验证只做 bilinear resize、tensor 转换和 checkpoint processor mean/std normalization。
不做 center crop，避免高瘦行人图像丢失头部和脚部。

默认 `data_backend=rust` 以 batch 为边界读取 JPEG/PNG 并输出拥有底层内存的 NumPy
`BCHW float32`，Python 通过 `torch.from_numpy` 共享该 allocation。每个 collate 从
PyTorch worker RNG 获取一个 batch seed，再用 ChaCha 派生逐图 seed；相同版本 Rust
backend 在固定全局 seed 下可重放，但不要求与 torchvision 的逐像素结果或随机序列
一致。`data_backend=python` 保留为显式 reference。PK identity sampler 继续使用 Python，
不改变 micro-batch 的 P-K 结构。

### 4.3 Transformers 固定视觉输入

目标 checkpoint 直接接收 BCHW tensor。adapter 调用官方：

```text
vision_model(pixel_values=images, interpolate_pos_encoding=True)
```

其 stride-14 convolution 完成 patch embedding，`392x196` 得到 `28x14 = 392`
tokens；位置 embedding 从预训练的 `27x27 = 729` 网格插值到非方形网格。训练 job
不接受 patchified/NaFlex checkpoint。

### 4.4 视觉前向与 SIE

无 SIE 时调用官方 `vision_model`，读取 `pooler_output`。

有 SIE 时在 patch/token embedding 后加入 camera embedding，再继续官方 encoder、
post-layernorm 和 attention pooling head。固定 BCHW 格式不使用 patch attention mask。

零值 SIE embedding 的结果必须与官方前向 bitwise 相同。SIE embedding 跟随当前 stage
的视觉塔冻结状态。

可选视觉空间池化与多层融合（默认关闭，保持与官方前向 bitwise 一致）：

- `vision_pool_mode=part_map` 按 `vision_part_splits`（默认 `[0.25, 0.60]`）将 `last_hidden_state` 切分为水平条带，复用共享 `vision_model.head` 与可学习 `part_probes`、零初始化残差门 `tanh(part_gates)` 融合回 `visual_raw`，不改变 `D=1152` 维度。
- `vision_multilayer_indices` 选择中间层输出，经独立 `LayerNorm` 与零初始化 `tanh(layer_gates)` 残差叠加到 `last_hidden_state`。
- `part_aux_loss_weight > 0` 在 `Siglip2ReIDTrainingModel.part_aux_heads` 上为 `part_aux_indices`（默认 `[0, 2]`）挂接仅训练期使用的 `BNNeck + classifier` 辅助分类头，不进入 `ModelEma` 与 `encode_retrieval`。
- `vision_attention_dropout` 直接写入全部 `encoder.layers[i].self_attn.dropout`；`vision_drop_path_rate` 通过前向 hook 施加与梯度检查点 RNG 重放兼容的线性深度 DropPath，不改变 `state_dict` 键。
- `vision_mixstyle_layers`（配合 `vision_mixstyle_prob`、`vision_mixstyle_alpha`、`vision_mixstyle_y_range`）在指定视觉 encoder 层上挂接躯干局部 Feature MixStyle 前向 hook（默认空列表关闭、零 `state_dict` 差异），仅在 `training` 且 `B >= 2` 时于 FP32 下对 `[y_start, y_end)` patch 行与非自身样本混合均值/标准差，头部与脚部 token 逐比特不变。

## 5. SigLIP 2 文本边界

### 5.1 Prompt 参数空间

三类 prompt 参数都位于 `text_model.embeddings.token_embedding` 的 hidden dimension：

```text
P_global              [context_length, text_hidden]
P_cam[c]              [context_length, text_hidden]
P_id[y] (training)    [context_length, text_hidden]
```

它们不是最终 feature dimension，也不经过随机投影层。

### 5.2 模板与 checkpoint-native padding

模板片段使用同 checkpoint tokenizer，并以 `add_special_tokens=False` 编码：

```text
prefix = "a photo of a"
suffix = "person ."
```

最终序列长度固定为 `max_position_embeddings`（目标模型为 64）。目标固定 checkpoint
使用 Gemma tokenizer 的右填充布局：

```text
prefix + learnable slots + suffix + EOS + PAD ... PAD
```

官方 processor 的文本输入只声明 `input_ids`，因此 adapter 不构造 padding attention
mask，也不额外插入 BOS。learnable prompt 只替换 slots 的 token embedding。

目标固定 checkpoint 的 `SiglipConfig` 包含遗留默认 special-token ID，与 checkpoint 的
Gemma tokenizer 不一致。adapter 以 tokenizer ID 为准，并验证这些 ID 位于模型词表内。

### 5.3 文本前向

SigLIP 2 文本塔不是 CLIP causal transformer。正确路径为：

```text
token embedding with injected slots
  + position embedding
  -> optional bidirectional padding mask
  -> text_model.encoder
  -> final_layer_norm
  -> final sequence position
  -> text_model.head
  -> L2 normalize
```

目标 checkpoint 的 final sequence position 是 PAD，这是 Transformers 官方
`SiglipTextModel` 的预训练 pooling 语义。禁止使用 causal mask、最大 token ID pooling
或不存在的额外 `text_projection`。

## 6. 两阶段训练

### 6.1 Stage-1：监督式 SigLIP prompt 对齐

Stage-1 默认冻结图像塔，只训练 prompt bank；文本塔默认冻结。对 PK micro-batch：

```text
S_ij = exp(logit_scale) * cosine(f_v[i], f_t[j]) + logit_bias
Y_ij = +1, person_id[i] == person_id[j]
       -1, otherwise

L_alignment = -mean_i sum_j log_sigmoid(Y_ij * S_ij)
```

所有同身份 image/text 组合都为正样本，不局限于对角线。完整 pairwise 矩阵同时覆盖
两个模态方向的关系，不再计算旧式双向 softmax CE。

Stage-1 feature cache 只在图像塔冻结时合法。缓存提取使用 eval transform 和当前
autocast policy，之后每个 epoch 只做 prompt/text 前向。

### 6.2 Stage-2：ReID + 全身份 SigLIP anchor

Stage-2 默认解冻视觉塔，保留冻结文本塔。每个训练身份生成 camera-agnostic anchor：

```text
anchor[y] = TextEncoder(P_global + P_id[y])
```

每张图像只把其标签对应 anchor 视为正，其余所有训练身份 anchor 为负：

```text
S_iy = exp(logit_scale) * cosine(f_v[i], anchor[y]) + logit_bias
Y_iy = +1, y == person_id[i]
       -1, otherwise
```

loss 采用 SigLIP 原生 reduction：按 anchor 维求和，再按 image row 求均值。其数值会随
训练身份数变化，这是有意行为，`alignment_weight` 需要通过真实实验调优。

标定：冻结的预训练值为 `t = exp(logit_scale) = 109.89`、`b = -15.93`。`cos = 0` 时
正 anchor 单独贡献 `-logsigmoid(b) = 15.93`，对特征的梯度量级为 `t / ||f_v||`，是
`L_id + L_triplet` 合计梯度的数倍；1040 个负 anchor 因 bias 极负而饱和，初始几乎不
贡献。默认 `alignment_weight = 0.1` 使该项约占 ReID 信号的五分之一。reduction 本身
不改，量纲只通过 `alignment_weight` 调节。

Stage-2 总损失：

```text
L_total = L_id
        + L_triplet
        + alignment_weight * L_alignment
        + tfc_weight * L_TFC
        [+ supcon_weight * L_supcon]
        [+ part_aux_loss_weight * L_part_aux]
        [+ L_clothes + clothes_adversarial_weight * L_CAL]
```

- `L_id`：BNNeck/linear + `classifier_type`（`linear | cosface | arcface`，非 `linear` 要求 `id_logit_scale=1.0`）cross entropy；`classifier_dropout` 仅作用于 `outputs["bn"]` 送入主分类器之前，不影响 BNNeck 统计、检索或 TFC。
- `L_triplet`：BN 前视觉 feature（`visual_raw`）的 batch-hard triplet，支持 `triplet_soft_margin` / `triplet_soft_scale` 与 `triplet_cross_camera_positives`。
- `L_supcon`：`supcon_weight > 0` 时在 `visual_raw` 上以 FP32 计算多正样本监督对比损失，支持 `supcon_temperature` 与 `supcon_cross_camera_boost`。
- `L_part_aux`：`part_aux_loss_weight > 0` 时对 `outputs["part_feats"][idx]`（`idx in part_aux_indices`）求均值 `L_id`。
- `L_alignment`：全身份文本 anchor SigLIP loss。
- `L_TFC`：camera-aware visual/text 双中心约束，定义见 6.3。
- `label_smoothing` 只作用于 `L_id` 与 `L_part_aux`。
- `init_stage1_checkpoint`（与 `resume` 互斥）验证 `stage == "stage1"` 及 `(model_id, dataset, num_train_ids, num_cameras, pid_camera_count_fingerprint, image_size, context_length)` 后仅加载 `retrieval_model.prompt_bank.*`，跳过 Stage-1 直接启动 Stage-2。

### 6.2.1 可选：PRCC 换衣对抗损失（CAL）

`clothes_adversarial_weight > 0` 时启用 Gu et al. CVPR 2022 的 clothes-based adversarial
loss，仅支持 `dataset=prcc`，其他数据集在配置校验阶段失败。衣服标签取
`(pid, 衣服组)`：camera A、B 为同一套衣服（组 0），C 为换衣（组 1），只为训练集中实际出现的
组合编号。

```text
logit_c = 16 * cosine(bn, w_c)
L_clothes = CE(logit_c(bn.detach()), clothes_id)                       # 只训练判别器
log p_c   = logit_c - log(exp(logit_c) + sum_{j in S-} exp(logit_j))     # w.detach()
q_c       = (1 - eps) * [c == clothes_id] + eps / |S+| * [c in S+]
L_CAL     = -sum_c q_c * log p_c                                         # 只训练 backbone
L_total  += L_clothes + clothes_adversarial_weight * L_CAL
```

`clothes_adversarial_epsilon`（`eps`，默认 `0.1`，范围 `[0, 1]`）可配置。

`S+` 为同一身份的全部衣服类，`S-` 为其他身份的衣服类，所以分母不含同身份的其他衣服，
backbone 不会因为分开同一个人的不同衣服而得到奖励。两条梯度路径不相交：一次 backward 等价
于官方实现的判别器/主干两个 optimizer。判别器从 Stage-2 第 1 个 epoch 起训练；对抗项从
Stage-2 局部 epoch `clothes_adversarial_start_epoch`（默认 2）起才计入，此前权重为 0。
判别器权重单独放在 `clothes` 参数组，学习率恒为 `clothes_classifier_lr`（默认 3.5e-4，
与官方 Adam 设置一致），不受 Stage-2 warmup/cosine 调度：否则 warmup 第 1 个 epoch 只有
`0.2 * lr = 2e-5`，对抗项开启时判别器仍停在随机水平。该组不参与 `grad_clip_norm` 的全局范数；衣服标签查表由训练集
派生，不写入 state dict。logit 在 autocast 之外以 FP32 计算。

### 6.3 Camera-aware Cross-modal TFC

训练 split 启动时统计 `count[y]` 与 `count[y,c]`。TFC 在 FP32 buffer 中维护：

```text
V_local[y,c], T_local[y,c]
V_global[y],  T_global[y]
```

每个 micro-batch 只执行一次图像前向。`V_local` 用
`normalize(FeatureHead(f_v_raw))` 更新；`T_local` 在 text tower eval 模式与
`no_grad` 下精确编码 `P_global + P_cam[c] + P_id[y]`。该 identity prompt 仅作为
Stage-2 TFC teacher，query/gallery 仍禁止使用。每个已观测 `(y,c)` 分别做 EMA；更新后
对该 identity 已初始化的 camera center 等权平均并归一化为 global center。

长尾 ID 使用静态 per-ID momentum。对 `log(count[y])` 做 min-max rarity 归一化，最高频
ID 使用 `tfc_momentum`，最低频 ID 使用 `tfc_tail_momentum`。所有 ID 等频时统一使用
head momentum。sample-level TFC 使用 effective-number class weight：

```text
w_y = (1 - beta_cb) / (1 - beta_cb ^ count[y])
```

权重归一化到 ID 均值 1，每项按 `sum(w_i * loss_i) / sum(w_i)` reduction。

当前 Stage-2 beta 同时组合局部和全局双中心：

```text
P_local[y,c] = normalize(V_local[y,c] + beta * T_local[y,c])
P_global[y]  = normalize(V_global[y]  + beta * T_global[y])
```

TFC 主项包括 retrieval feature 到 local/global prototype 的 cosine distance、纯视觉
feature 到 text local center 的 cross-modal distance，以及跨相机多正样本 InfoNCE。
`tfc_cross_modal_space=post_neck` 保持原始跨模态输入；实验选项 `pre_neck`
只将直接 cross-modal distance 的视觉输入改为 `normalize(f_v_raw)`，使其与
Stage-1 图文对齐空间一致。visual prototype 更新、local/global 与跨相机
InfoNCE 仍使用 BNNeck 后的检索空间，teacher 仍为 no-grad。该选项记录在
checkpoint metadata 中，缺少该字段或字段不同的 checkpoint 不可用新代码
恢复；历史实验使用其保留的原始代码快照复现。
InfoNCE 以同 ID 异相机已初始化 prototype 为正，不同 ID prototype 为负。

训练相机的 ID 共现数加 Laplace smoothing 形成 off-diagonal prior。可学习
`camera_transfer_logits[C,C]` 经 diagonal/active-camera mask 和 row softmax 得到有方向
转移概率；在可用正相机子集内重新归一化得到权重 `w`。
令 `P = sum_positive(w * exp(score))`、`N = sum_negative(exp(score))`，
跨相机目标为 `log(P + N) - log(P)`，分子与分母使用相同正样本质量。
实现以 `softplus(log(N) - log(P))` 的 log-space 形式避免正样本占优时相减抵消。
任意正样本分数的偏导非正；这不保证共享参数更新或最终 mAP 改善。
该训练目标标记为 `tfc_version=camera_aware_cross_modal_v2`，旧版本 checkpoint
不可用于恢复训练；历史对照继续用归档源码复现，不增加旧目标兼容分支。另计算
`KL(prior || transfer)` 防止退化。无异相机正样本、无负样本或单相机数据返回可反传
FP32 零值，不产生 NaN。

```text
L_TFC = (lambda_l * L_local + lambda_g * L_global
       + lambda_m * L_cross_modal + lambda_c * L_cross_camera)
        / (lambda_l + lambda_g + lambda_m + lambda_c)
        + lambda_r * L_transfer_reg
```

保持 update-before-score；当前 batch 可使用刚初始化的 local/global center。若
`tfc_weight=0`（或经 `tfc_weight_schedule` 衰减到 0），完全跳过 teacher 文本前向、center update 和 TFC loss。TFC 只在 Stage-2
训练使用，推理不读取 center、统计或 transfer matrix。

TFC v3 可选扩展（全部关闭时由 `resolve_tfc_version` 保持 `camera_aware_cross_modal_v2`，任一启用时升级为 `camera_aware_cross_modal_v3`）：

- `tfc_weight_schedule`（`constant | cosine | linear`）与 `tfc_min_weight_ratio` 按 Stage-2 局部 epoch 衰减 `tfc_weight`。
- `tfc_use_camera_groups=true` 在 PRCC 上按 `(A/B -> 0, C -> 1)` 做分组等权聚合（其他数据集默认按单相机恒等分组）。
- `tfc_global_exclude_self_camera=true` 使 `L_global` 仅朝异组/异相机原型对齐。
- `tfc_cross_camera_weighting`（`learned | uniform | inverse_hard`）与 `tfc_cross_camera_hard_alpha` 支持 outside-log SupCon 加权。
- `tfc_cross_modal_mode`（`cosine | centered_cosine | infonce`）与 `tfc_cross_modal_temperature` 支持去均值与对比式跨模态对齐。

### 6.3.1 可选：相机原型差分引导的正交子空间剥离（Prototype-Guided Orthogonal Subspace TFC）

当 `ortho_nuisance_rank > 0`（默认 `0` 关闭，零 `state_dict` / metadata 差异）时，启用三支柱正交子空间剥离，支持四种模式 `ortho_mode ∈ {adaptive, static, spectral, spectral_post}`：

1. **分组去均值 SigLIP 2 文本先验 $B_0 \in \mathbb{R}^{r \times D}$ 与先验协方差 $\Sigma_{B_K}$**：启动时用冻结 SigLIP 2 文本塔（原生右填充、无 BOS、末位池化）编码 `ortho_prior_preset`（`unified | clothes | camera_env`）分组干扰属性词表，组内去均值消除通用“人像均值锥”后在 FP32 下 SVD 取前 $r$ 维正交基 $B_0$ 与前 `K = ortho_prior_rank`（`0` 时默认等于 $r$）维构造归一化先验协方差 $\Sigma_{B_K} = \frac{1}{K} B_K^\top B_K$，均注册为常量 buffer 存入 `state_dict`。
2. **正交基构造与投影**：
   - `static`：使用固定文本先验正交基 $B_0$；
   - `adaptive`：以零初始化瓶颈 Cross-Attention（`ortho_attn_dim`, `ortho_num_heads`, `ortho_detach_tokens`, `ortho_detach_projection`）结合视觉 `last_hidden_state` 输出 $M(x)$，在禁用 autocast 的 FP32 下执行行归一化 + 正则化 Cholesky Gram 正交化 $G = \hat{M}\hat{M}^\top + \epsilon I_r$ 得到 $U(x) \in \mathbb{R}^{D \times r}$；
   - `spectral`：训练期按 `ortho_spectral_update_interval` 与 `ortho_spectral_momentum` 维护 EMA 平滑的跨模态融合协方差 buffer `nuisance_cov`（FP32 `torch.linalg.eigh` 取前 $r$ 个特征向量，规避每图捷径并支持 EMA/checkpoint 序列化）；
   - `spectral_post`（**PRCC 主推的 Stage-2B 冻结主干校准模式**）：Stage-2A 全部 epoch 在全维空间以 `ortho_strength=0` 训练（如 TFC v3），彻底避免训练期子空间逃逸；在最终评估前冻结主干，仅在训练划分确定性 `train_eval` loader 上提取投影前 `visual_raw`，经 `compute_spectral_covariances_from_features` 闭式计算精确的 `(pid, cam)` 原型差分协方差 $\Sigma_\Delta$ 与融合算子 $S = (\lambda_\Delta \Sigma_\Delta + \lambda_{\text{prior}} \Sigma_{B_K} - \lambda_{\text{bio}} \Sigma_{\text{bio}}) / (\lambda_\Delta + \lambda_{\text{prior}})$，先记录校准前 `pre_ortho_mAP` / `pre_ortho_rank_1`，再将精确 `nuisance_cov` 同步写入 live 模型与 `ModelEma` 影子（`ModelEma.set_shadow_tensor`），刷新冻结相机文本缓存后完成最终评估与 checkpoint 保存。
   投影均在 FP32 下执行 $f_v^\perp = f_v - \gamma U(U^\top f_v)$（`adaptive/static/spectral` 使用线性退火 `OrthoStrengthSchedule`，`spectral_post` 校准后取 $\gamma = \text{ortho\_max\_strength}$）。Stage-1 完全绕过投影（兼容缓存与 `init_stage1_checkpoint`）；Stage-2 中 `L_alignment` 与独立原型差库 $V_{\text{raw}}[y, c]$ 保留在投影前 $f_v$，而 `L_triplet` / `L_supcon` / `FeatureHead (BNNeck)` / `L_id` / `TFC v3` / `encode_retrieval` 全部运行在 $f_v^\perp$ 上。`ortho_project_text=true` 时对 Stage-2 检索文本与 TFC 文本教师同步施加全局投影 $(I - U_{\text{global}} U_{\text{global}}^\top)$，不影响 `inference_text_cache`。
3. **无服装标签的相机原型差自监督**：独立 `RawVisualPrototypeBank`（挂在训练封装模型上、不进 `ModelEma`、推理期绝不访问、支持 FP16 事务回滚）追踪投影前 $V_{\text{raw}}[y, c]$ 与跨相机中心 $\hat{\mu}_y$，对每条异相机差做 Gram-Schmidt 正交化得 $\tilde{\Delta}_{i,c'} \perp \hat{\mu}_{y_i}$；`adaptive` 模式在 FP32 下最小化 $\mathcal{L}_{\text{ortho}} = \lambda_\Delta \mathcal{L}_\Delta + \lambda_{\text{bio}} \mathcal{L}_{\text{bio}} + \lambda_{\text{prior}} \mathcal{L}_{\text{prior}}$，`spectral` / `spectral_post` 模式直接将其汇聚为跨相机差分协方差 $\Sigma_\Delta$。

`logit_scale` 和 `logit_bias` 读取预训练值后永久冻结，不进入 optimizer。归一化、logit、
bias 和 `logsigmoid` 在 FP32 中计算。

## 7. 冻结、缓存与优化器

默认冻结策略：

```text
Stage-1 vision: frozen
Stage-2 vision: trainable
text tower: frozen
Stage-2 prompt bank: trainable
logit_scale / logit_bias: frozen
```

两个 stage 都使用同一个 `StageLRScheduler`：线性 warmup 后 cosine 衰减，按 epoch 缩放
每个 param group 的 base lr，保持 backbone / new 的比例；标记 `fixed_lr` 的组（CAL 判别器）
保持常数。默认两阶段都是 `cosine` +
5 epoch warmup。Stage-1 的 stage epoch 从 1 起算，Stage-2 从 `stage2_first_epoch` 起算。

文本身份 anchor：

- prompt bank 和 text tower 都冻结：全 Stage-2 只编码一次。
- 任一可训练：每个 Stage-2 epoch 重新编码并 detach。

camera retrieval text：

- prompt bank 和 text tower 都冻结：每个 camera 只编码一次。
- 否则在线编码。

视觉塔训练时，`image_encoder_frozen_layers = N > 0` 额外冻结 patch/position embedding
与前 N 个 encoder block（So400m 共 27 个），SIE 仍跟随视觉塔冻结状态。默认 0 训练整座
视觉塔。

AdamW 参数分组：

- `vision_model.*` 使用 `image_encoder_lr`。`image_encoder_layer_decay = d < 1` 时启用
  layer-wise LR decay：embedding 层号 0、第 i 个 block 层号 i + 1、post-layernorm 与
  pooling head 层号 L + 1，层号 k 的学习率为 `image_encoder_lr * d^(L + 1 - k)`，每个层号
  独立成组，且按层号降序排列，保证 `param_groups[0]`（W&B `lr`）是未衰减的
  `image_encoder_lr`。`d = 1` 时分组与未启用时完全相同。
- prompt、classifier、`part_aux_heads`、视觉额外池化/多层参数（`extra_pooling_parameter_names()`）、TFC transfer logits、BNNeck、可训练文本塔使用 `lr`。
- 一维参数、bias、prompt、SIE、TFC transfer logits 与视觉额外池化/多层参数（`part_probes`、`part_gates`、`layer_gates`、`multilayer_norms`）不做 weight decay。
- 2D+ 视觉主干矩阵使用 `backbone_weight_decay`（`null` 时回退到 `weight_decay`，默认 `1e-4`），其余 2D+ 矩阵使用 `weight_decay`。
- `l2sp_weight > 0` 时在加载预训练 SigLIP 2 后（且在任何 resume 恢复之前）快照视觉主干矩阵权重 `p0`（不写入 checkpoint），在每次成功的 `precision.step` 之后、`model_ema.update` 之前执行解耦 L2-SP 拉回。

## 8. 24GB 单卡 precision 与梯度累积

默认：

```text
micro batch = 64            (P = 16 identities x K = 4 instances)
gradient accumulation = 1
effective optimizer batch = 64
eval batch = 128
gradient checkpointing = on
precision = auto
grad clip norm = 5.0
```

`batch-size` 是真实 pairwise / triplet mining 范围，梯度累积不会扩展它。因此默认
recipe 把整个 PK batch 放进单个 micro-batch，累积固定为 1。`batch-size 8` 且
`num-instances 2` 时每个 batch-hard anchor 只有 1 个正样本和 6 个负样本，挖掘退化，
这是必须避免的配置。PRCC 最少的训练身份有 52 张图，MSMT17 有 6 张，`K=4` 均不丢身份；Market-1501 有
15/751 个身份不足 4 张，会被 `IdentityBalancedBatchSampler` 跳过。

Stage-2 显存量级（默认 recipe）：静态约 13GB（全部参数 FP32、视觉塔的梯度与 AdamW
双状态、autocast BF16 权重缓存、TFC prototype buffer），梯度检查点下每张图激活约
40MB，batch 64 合计约 16GB。禁用 gradient checkpointing 会把每图激活推到 400MB 以上。

梯度裁剪在 optimizer step 之前执行：FP16 路径先 `GradScaler.unscale_`，BF16/FP32
路径该调用是 no-op，两条路径都对未缩放梯度做 `clip_grad_norm_`。`grad_clip_norm = 0`
关闭裁剪。

precision 解析：

```text
auto + CUDA BF16 support -> bf16
auto + other CUDA        -> fp16 + GradScaler
auto + CPU               -> fp32
```

显式请求不支持的低精度必须启动失败，禁止静默回退。

梯度累积以窗口为单位：

1. 每个窗口开始执行一次 `zero_grad(set_to_none=True)`。
2. 每个 micro-batch loss 除以该窗口的实际长度后 backward。
3. 每个窗口只执行一次 optimizer/scaler step。
4. epoch 尾部不足 4 个 micro-batch 时按实际长度归一化。
5. FP16 overflow 跳过的窗口不计为 W&B optimizer update step，并回滚该窗口触及的
   TFC local/global center 与 initialized mask。

`model_ema_decay > 0` 时维护 Stage-2 权重 EMA：在首个 Stage-2 训练 epoch、Stage-2 冻结
之后，对 retrieval model 当时可训练的参数和全部浮点 buffer（BNNeck running stats）建立
影子副本；每个成功的 optimizer window 之后执行
`shadow <- decay_t * shadow + (1 - decay_t) * live`，其中 `decay_t = min(decay, t / (t + 1))`、
t 为已完成的更新次数；前 `1 / (1 - decay)` 次更新等价于均匀平均并丢弃初始化快照（包括
BNNeck 未训练的默认统计量），之后才是指数平均。FP16 跳过的窗口不更新。分类器和 TFC bank
不参与检索，因此不纳入 EMA。验证时换入 EMA 权重提取特征，结束后恢复训练权重；主 `mAP`、
`best.pth` 选择与最终 epoch 报告都基于 EMA 权重，同时额外报告训练权重的 `raw_mAP` /
`raw_rank_1`。

Stage-1 cache、anchor/camera cache、训练和验证使用同一 precision controller。落到 CPU
进行 ReID 距离计算的最终 feature 强制转换为 FP32。

## 9. 推理与评估

每个 query/gallery 样本执行同一路径：

1. 解析 camera ID。
2. 编码 SigLIP 2 图像 feature。
3. `fused` 模式组合 global + camera prompt 并编码文本。
4. 应用共享 feature head。
5. 输出归一化 feature。
6. 计算 cosine retrieval。

标准协议排除同身份同 camera gallery。主指标始终是无 rerank mAP/CMC；rerank 只能作为
额外报告，不能覆盖主指标。

默认数据集是 PRCC（RGB），采用 CAL multi-shot 协议：`test/A` 全部图像为 gallery，
`test/C`（换衣）为主 query，决定 `mAP`/`rank1` 与 `best.pth`；`test/B`（同衣）作为
额外 query 对同一 gallery 评估，报告为 `same_clothes_mAP` / `same_clothes_rank_1`；
它不参与模型选择，只在最终 Stage-2 epoch 计算。
A/B/C 同时是 camera ID，camera prompt 与 SIE 按标准 camera 元数据使用。训练只用
`rgb/train`。

模型选择不得读取 test 标签。`validation_holdout_ids > 0`（PRCC 默认 20）按
`validation_holdout_seed`（默认 0）从训练集整体留出身份，以同样的 A/C/B 协议验证（留出身份必须有 A 和 C 图像，B 可缺），
且完全不加载 test split；调参结束后以 `validation_holdout_ids=0` 在全部训练身份上重训，
配置校验强制 `validation_interval >= epochs`，只在最终 epoch 评估 test。PRCC
checkpoint metadata 记录 `validation_holdout_ids`（留出时再记录 seed），与 pid-camera
fingerprint 一起阻止跨设置 resume；Market-1501/MSMT17 metadata 不含这些键，保持既有
schema 3 checkpoint 可续训。Stage-2 epoch 数须比较不同 `epochs` 运行的最终 epoch 留出
mAP 来选，不能取单次运行内 `best.pth` 的 epoch：cosine 调度随 `epochs` 伸缩。

`fused` 验证在同一次图像前向中同时得到 image-only 视图，额外报告 `image_only_mAP` /
`image_only_rank_1`，主 mAP 仍由配置的 `retrieval_mode` 决定。PRCC gallery 全为
camera A、主 query 全为 camera C，camera 文本只给两侧各加一个与身份无关的偏移，无法像
MSMT17 那样校正不同 gallery camera 的偏差，因此 fused 相对 image-only 的收益必须由该
指标实测确认。当启用 `ortho_mode=spectral_post` 时，最终 Stage-2 epoch 在执行 Stage-2B
校准前会先报告校准前 `pre_ortho_mAP` / `pre_ortho_rank_1`，校准后的正交补空间指标作为主
`mAP` / `rank1` 并写入最终 checkpoint。

`flip_tta` 默认关闭。开启时对每张 query/gallery 图像额外前向一次水平镜像视图，把两个
已归一化特征相加后重新归一化，评估成本翻倍。这相对本项目主结果表所对比的公开
Image-to-Image 基线是协议偏移，必须显式开启并在结果中声明，不能作为默认主指标。

默认评估 backend 为 Rust：Torch 保留 L2 normalization 与矩阵乘法，按 query chunk
生成完整 gallery 分数；Rust 对每个 query 执行确定性排序、同身份同 camera 过滤和
AP/CMC 聚合。同分时使用 gallery 原始索引升序作为 tie-break。该路径不常驻完整
`Q x G` score matrix；显式 `evaluation_backend=python` 仅用于差分和诊断。

k-reciprocal rerank 的主结果地位不变。Rust production 路径分块计算精确全局距离，
只保留所需 top-k，并以 CSR affinity 与 CSC posting list 执行 reciprocal expansion、
query expansion 和 Jaccard minima。列归一化转置语义、`round(k1/2)` banker-rounding
和 lambda 混合必须与 Python 稠密 reference 一致。reciprocal CSR 确定后，Torch 以第二次
分块距离 pass 提取每条 affinity edge 的精确距离，避免 Rust 标量 dot reduction 改变
排序。最终 rerank 距离在 `1e-6` 容差内视为并列，并按 gallery 原始索引排序；Python
reference 与 Rust 使用同一规则。该实现将常驻内存从稠密 `O(N^2)`
降为 `O(chunk*N + sparse affinity)`，但精确近邻计算仍为 `O(N^2 D)`。

## 10. Checkpoint 契约

新 checkpoint schema version 为 3，并保存：

- `backbone_family = siglip2`；
- Hugging Face model ID；
- feature dimension；
- image size、patch size、patch count、最大 patch budget、vision input format；
- text padding side、BOS/padding-mask layout；
- resolved precision；
- dataset、训练 ID/camera 数、pid-camera count SHA-256 fingerprint；
- TFC 版本、全部 TFC 超参数、beta schedule、Stage-2 epoch offset、双中心/mask/统计
  buffer 与 camera transfer logits；
- model 和 optimizer state；
- FP16 GradScaler auxiliary state；
- 启用 EMA 时 auxiliary state 的 `model_ema`（decay、update 计数与影子权重）；
  `model_state` 始终是训练权重；
- epoch、stage、best mAP 和验证指标。

`image_encoder_frozen_layers`、`image_encoder_layer_decay`、`model_ema_decay` 及上述新增正则化、分类器、metric/SupCon、视觉池化/多层/辅助头、TFC 调度、TFC v3 与正交子空间（`ortho_nuisance_rank > 0` 时的 `ortho_*` 全字段）选项仅在取非默认值时写入 resume metadata，保证旧版默认 schema-3 checkpoint 仍可续训。`clothes_adversarial_weight > 0` 时同时写入它、`clothes_adversarial_start_epoch`（非默认时再写入 `clothes_adversarial_epsilon`），model state 额外包含 `clothes_classifier.weight`。EMA 开关与 checkpoint 中是否存在 `model_ema` 不一致时明确失败。

resume 必须先验证 metadata，再加载 model state。旧 checkpoint 缺少 SigLIP 2 schema，
或 model/image/feature/precision 字段不一致时明确失败。旧 OpenAI CLIP state dict 不做转换。

## 11. W&B 契约

Stage-1 训练指标：

```text
loss
alignment_loss
lr
```

Stage-2 训练指标：

```text
loss
alignment_loss
reid_loss
triplet_loss
triplet_active_fraction
supcon_loss
part_aux_loss
tfc_loss
tfc_local_loss
tfc_global_loss
tfc_cross_modal_loss
tfc_cross_camera_loss
tfc_transfer_reg_loss
tfc_cross_camera_coverage
clothes_loss
clothes_adversarial_loss
clothes_accuracy
ortho_loss
ortho_delta_loss
ortho_bio_loss
ortho_prior_loss
ortho_delta_coverage
ortho_nuisance_energy
ortho_strength
lr
```

未启用 CAL 时三个 `clothes_*` 指标恒为 0；启用时 `loss` 包含只作用于判别器的
`clothes_loss`，`clothes_accuracy` 为判别器在当前 batch 上的衣服分类准确率。

`stage*_train_step` 统计成功的 optimizer update window。step 指标为窗口内 micro-batch
均值；epoch 指标为所有 micro-batch 的均值。metadata 必须记录 requested/resolved
precision、micro/effective/eval batch、累积步数、gradient checkpointing、patch 信息、
`data_backend`、`evaluation_backend`、worker/pin/prefetch/persistent 配置和 evaluation
chunk size。运行后端字段只作为实验 provenance；schema 3 另外将 dataset、训练标签
fingerprint 和全部 TFC 配置纳入 resume 兼容性校验。schema 2 Stage-2 checkpoint 明确
拒绝恢复，不执行旧 center 迁移。

## 12. 验收标准

实现必须满足：

1. 默认模型 ID 为 `google/siglip2-so400m-patch14-384`。
2. 默认固定格式以 BCHW 接收 `392x196` 并产生 392 tokens；H-W-C patch utility
   的低层顺序测试同样生成 392 patches。
3. tiny 固定 SigLIP 2 无 SIE、零 SIE 与官方 vision forward 一致。
4. learnable slots 使用真实 token embedding 时，文本 adapter 与官方固定右填充 forward
   一致。
5. 图像和文本最终 feature dimension 相同且归一化。
6. Stage-1 同身份多正样本和 Stage-2 全身份 anchor 使用原生 sigmoid loss。
7. `logit_scale/logit_bias` 冻结且不在 optimizer。
8. `label_smoothing` 不影响 alignment loss。
9. accumulation 尾窗口梯度不被低估，W&B step 按 optimizer window 计数。
10. FP16 scaler 和 SigLIP metadata 可 checkpoint/resume。
11. 推理路径永远不访问 identity prompt、TFC center、训练统计或 camera transfer matrix。
12. Camera-aware TFC 的 pid-camera 路由、双中心 EMA、class balance、跨相机 InfoNCE、
    单相机退化与 schema 3 state round-trip 均有离线测试。
13. `uv run cargo test --manifest-path rust/Cargo.toml --locked` 和
    `uv run python -m unittest discover -s tests` 全部通过。
14. Rust/Python 主评估差分在相同 feature 上达到 `1e-12` 聚合一致性；小规模稀疏
    rerank 与稠密 reference 距离/指标误差不超过 `1e-6`。
15. 原生 eval resize 的 shape/dtype/contiguous 契约一致，fixture 最大误差不超过一个
    8-bit 量化步长对应的归一化值；固定 seed 的 Rust 增强可重放。
16. train、feature evaluation 和 native benchmark 三个入口均由 Hydra typed config
    管理；各自 `--help` / `--cfg job` 可输出组合配置，训练入口显示 dataset config
    group，且不存在旧 `clip_*` 字段或 argparse 参数路径。

## 13. 明确不做

- 不加入旧 CLIP backend 或兼容 alias。
- 不迁移旧 T2C-CLIP checkpoint。
- 不引入 DDP、FSDP、DeepSpeed。
- 不将默认固定 backbone 改为 NaFlex。
- 不改成 Text-to-Image ReID。
- 不让测试身份 prompt 进入推理。
- 不把 rerank 指标当作主结果。
- 不加入 GPU JPEG decode、HNSW/ANN 或近似 rerank。
- 不支持缺失原生扩展时的自动 Python fallback；Python backend 只能显式选择。
