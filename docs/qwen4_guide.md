# Qwen4-35B-A3B 兼容适配说明

项目默认的 **Qwen2.5-VL-3B-Instruct** 仍用于测试/本地 16GB 训练；本页说明如何把同一套
训练 / 评测 / 推理代码切到 **Qwen4-35B-A3B**（`Qwen/Qwen4-35B-A3B`）。

## 1. 硬件现实检查（先看这个）

Qwen4-35B-A3B 在 Hugging Face 上 `model_type=qwen4_moe`，transformers 5.27 内置
`Qwen4MoeForConditionalGeneration`。用真实配置在 meta device 上统计：

| 部分 | 参数量 | bf16 权重 |
|---|---:|---|---:|
| MoE 路由专家（256 个，3D 参数） | 32.21 B | 64.4 GB |
| n-gram / PLE 嵌入表 | 20.50 B | 41.0 GB |
| 注意力（稀疏注意力 + GatedDeltaNet） | 1.30 B | 2.6 GB |
| embed_tokens / lm_head | 1.02 B | 2.0 GB |
| 视觉塔 | 0.45 B | 0.9 GB |
| 其他（hyper-connection、shared expert 等） | 0.49 B | 1.0 GB |
| **合计** | **55.96 B** | **≈114 GB** |

- **本机 RTX 5060 Ti 16GB 不能训练/推理 bf16 的 35B**（权重都放不下），本仓库也**没有**在本机下载或训练 35B，只做了兼容性验证。
- Colab **L4 22.5GB / A100 40GB 同样不能 bf16 训练**：Unsloth 的基准是 bf16 LoRA 峰值约 **84GB**（1024 token、rank 16、含专家）。
- 可行路线（来自 Unsloth 官方 Qwen4 训练指南，非本项目实测）：
  - 官方 **FP8** 权重 `Qwen/Qwen4-35B-A3B-FP8` 约 **60GB**，需 **compute capability ≥ 8.9**（H100/H200/L4/RTX 4090/RTX PRO 6000 96GB）。A100 是 sm80，transformers 会把 FP8 反量化回 bf16，直接 OOM。FP8 LoRA 峰值约 **57GB**。
  - **bnb-4bit 预量化** `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`（45.4GB：路由专家 NF4、n-gram 表 FP8、其余 BF16），配合 Unsloth 的 `offload_layers="auto"` 可在 T4 High-RAM 上跑；**纯 transformers/PEFT 不支持**：`replace_with_bnb_linear` 只替换 `nn.Linear`，而 Qwen4 的 256 个专家是 3D `nn.Parameter`，不会被量化。
  - GGUF QLoRA / Unsloth 4-bit 路线请直接使用 Unsloth 的 notebook，不在本项目代码范围内。

## 2. 本项目做了什么兼容

核心抽象在 `src/qwen_video_decision/model_compat.py`，按模型 config 的 `model_type` 自动分流，Qwen2.5-VL 路径保持不变：

| 方面 | Qwen2.5-VL | Qwen4 |
|---|---|---|
| 模型类 | `Qwen2_5_VLForConditionalGeneration` | `AutoModelForImageTextToText` → `Qwen4MoeForConditionalGeneration`（`trust_remote_code=True`） |
| Processor | 原生 | 远程代码 `Qwen4VLProcessor`（`trust_remote_code=True`，依赖 `tiktoken`、`xgrammar`） |
| Chat 渲染 | Jinja，`tokenize=False` 传 `text` | Python encoder，**无 Jinja**；`apply_chat_template(tokenize=True, reasoning_effort="off")` 得到 ids，再传 `input_ids=...` |
| 视频 | qwen_vl_utils 解码帧张量 + `video_metadata` → `second_per_grid_ts` | 解码帧张量 + `video_metadata`（必须保留，否则 `replace_video_token` 报 `KeyError`）；forward 无 `second_per_grid_ts`，改传 `mm_token_type_ids` |
| 视频像素预算 | processor 级 `min_pixels/max_pixels` 生效 | processor 级只对图片生效；**视频**必须写在每个 video 条目里由 qwen_vl_utils 缩放。`vlm.encode_conversation(..., video_min_pixels=, video_max_pixels=)` 自动注入 |
| 训练目标 | JSON 答案（非 thinking） | `reasoning_effort="off"`（非 thinking，答案无 `<think>`） |
| 上下文 | 128K | 原生 1,048,576 token（`max_position_embeddings`） |

涉及模块：
- `vlm.py`：`encode_conversation` 按 processor 类型分流；`with_video_pixels`；`unwrap_video_metadata`；`model_input_keys_for`。
- `model_compat.py`：`load_processor` / `load_model`（含 `quantization="fp8"`、`device_map`）/ `lora_target_pattern` / `is_qwen4_processor` / `needs_remote_code`。
- `train.py`：`VideoDecisionDataset` 自动取输入键并把视频像素预算传给编码器；`collate_fn` 支持无 `second_per_grid_ts`；模型加载与 LoRA 正则通用化。
- `evaluate.py` / `infer.py`：通用加载器 + Qwen4 输入路径；新增 `--quantization` / `--device-map`。
- `teacher_label.py`：本地后端支持 Qwen4 的 `trust_remote_code`、Python chat encoder 和图片输入。
- `make_eval_set.py`：`compare` 支持 `--model`。
- `configs/train_qwen4.yaml`：Qwen4 专用配置（FP8、GDN 目标层、独立输出目录）。
- `scripts/colab_train.ipynb`：快捷设置新增 `MODEL_PRESETS`（`qwen2.5-vl-3b` / `qwen4-35b-a3b-fp8`），评测单元自动读取 `model.base` 与 `quantization`。

### LoRA 目标层

Qwen4 40 层中 30 层是 GatedDeltaNet（`linear_attn.in_proj_qkv/z/a/b`、`out_proj`），10 层是稀疏全注意力（`self_attn.q/k/v/o`）。只配 `q/k/v/o/gate/up/down` 会漏掉 30 层 GDN，且 `gate/up/down` 只匹配到 shared expert（路由专家是 3D 参数，PEFT LoRA 不会挂到它们）。`configs/train_qwen4.yaml` 的目标层（r=16）共匹配 **310 个模块、约 21.2M 可训练参数**：

```yaml
target_modules: [q_proj, k_proj, v_proj, o_proj,
                 in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj,
                 gate_proj, up_proj, down_proj]
```

正则 `.*language_model\..*\.(names)$` 中的字面量 `.` 可避免 `k_proj` 误匹配 `indexer.index_qk_proj`（`index_qk_proj` 是 3D 的稀疏注意力索引投影，不纳入 LoRA）。

## 3. 本地已做的验证（不代表 35B 已完整训练）

- 真实 Qwen4 processor：视频/图片编码、`reasoning_effort="off"`、`video_metadata` 保留、`save_pretrained`/重载。
- 真实 Qwen4 config 的 meta-device 统计、PEFT LoRA 正则匹配（310 模块）。
- 极小 Qwen4 MoE 模型（自建 config）：bf16 forward/backward、gradient checkpointing、generate、LoRA（含 GDN 层）。
- 极小 Qwen4 模型 FP8：权重加载成功、PEFT LoRA 包装成功；前向 kernel 需要 `triton`（Windows 本机未安装，Colab Linux 自带）。
- `VideoDecisionDataset` + `collate_fn` 在真实 val 样本上的批处理（无 `second_per_grid_ts`、labels 掩码、padding 正确）。
- 单元测试：`tests/test_qwen4_compat.py` 17 项 + 原 84 项，共 101 项全部通过。

**未验证 / 限制**：
- 没有下载或运行 35B 真实权重（113.7GB bf16 / 60.2GB FP8）。
- FP8 在真实 H100 上的完整训练未跑过；本机 sm120 只验证到加载+LoRA 包装。
- `train.py` 里 optimizer 是 `torch.optim.AdamW`（未用 8-bit Adam），35B 的 optimizer state 会随可训练参数增长（LoRA 约 21M 参数，可接受）。
- Qwen4 的 `attention_mask` 稀疏注意力在 `sdpa` 下走 `build_attention_mask_from_topk`，本机极小模型 bf16 已验证；真实 35B 的长上下文显存开销未测。
- 评测/推理的 `--device-map auto` 路径未在真实 35B 上验证。

## 4. 怎么用

### 本机（只能跑 Qwen2.5-VL-3B 测试）

```powershell
.\.venv\Scripts\python.exe -m qwen_video_decision.train --train-config configs/train.yaml --data-config configs/data.yaml
```

### 大显存 GPU（H100 80GB / RTX PRO 6000 96GB）上的 Qwen4

```bash
pip install -e ".[dev]"          # 或 scripts/setup_colab.sh；需要 tiktoken、xgrammar
python -m qwen_video_decision.train \
  --train-config configs/train_qwen4.yaml --data-config configs/data.yaml
# 评测（需显式传与训练一致的 model / quantization）：
python -m qwen_video_decision.evaluate \
  --split data/eval_set/eval.jsonl --model Qwen/Qwen4-35B-A3B-FP8 \
  --quantization fp8 --adapter outputs/qwen4-35b-a3b-lora-v1/final
```

### Colab Notebook

在 `scripts/colab_train.ipynb` 的「训练设置快捷修改」格把 `MODEL_PRESET` 改成
`"qwen4-35b-a3b-fp8"`，并把 `output_dir` 改成 `outputs/qwen4-35b-a3b-lora-v1`。
评测格会自动读取 `model.base` 和 `quantization`。**注意**：L4/A100 40GB 无法跑 FP8 35B，
需要 H100 80GB 等 sm89+ 大显存运行时。

## 5. 常见问题

- **`ImportError: No module named 'tiktoken'` / `xgrammar`**：Qwen4 远程代码的 tokenizer 需要这两个包，已加入 `pyproject.toml` 与 `scripts/setup_colab.sh`。
- **`KeyError: 'video_metadata'`**：调用 Qwen4 processor 时必须传 `video_metadata`；本项目的 `vlm.py` 已自动保留，`unwrap_video_metadata` 只在送入模型前丢弃它。
- **`expected m1 and m2 to have the same dtype`**：Qwen4 视觉输入 `pixel_values_videos` 是 float32，模型是 bf16；`Qwen4MoeForConditionalGeneration` 内部会把 `pixel_values` 转到 `visual.dtype`，极小模型已验证无需手动转换；若自建脚本直接 forward，请确保 dtype 一致。
- **视频分辨率不生效**：检查是否通过 `encode_conversation(..., video_min_pixels=, video_max_pixels=)` 传入，或 video 条目里自带 `min_pixels/max_pixels`。
- **`bitsandbytes 4bit` 报错**：本项目在 Qwen4 上明确不支持 bnb 4-bit（见 `_quantization_config`）；请用官方 FP8 或 Unsloth 预量化版本。
