# Colab（L4 22.5GB / A100 40GB）训练方案

目标：把本项目迁移到 Google Colab 训练 Qwen2.5-VL-3B LoRA 决策模型，
尽量利用显存、降低断线损失、并保证结果可复现。

> **模型说明**：当前 v2 的 Qwen2.5-VL-3B 训练仅用于测试。项目已兼容 Qwen4-35B-A3B
> （`configs/train_qwen4.yaml`、Notebook 的 `MODEL_PRESET`），但 35B 的 bf16 权重约 114GB、
> FP8 约 60GB，需要 H100 80GB / RTX PRO 6000 96GB 等 sm89+ 大显存；L4/A100 40GB 与本机 16GB
> 无法直接训练。详见 [qwen4_guide.md](qwen4_guide.md)。

## 1. 环境要点（最重要）

Colab 预装了与驱动匹配的 CUDA 版 PyTorch，**不要执行 `uv sync` 或重装 torch**（会浪费
数 GB 下载并可能破坏 GPU 支持）。项目已提供 `scripts/setup_colab.sh`，只安装缺失的包：

```
transformers>=5.0,<6   datasets>=5.2   huggingface-hub>=2.4,<3
peft>=0.15             accelerate>=1.4  qwen-vl-utils>=0.0.14
eva-decord>=0.6.1      opencv-python-headless>=4.10  pyyaml  safetensors  einops
```

- **为什么必须一起升级 `datasets`**：Colab 预装的 `datasets 5.0.x` 要求
  `huggingface-hub<2.0`，而 `transformers 5.x` 要求 `huggingface-hub>=2.4`，两者冲突，
  `pip install` 会报 `datasets 5.0.1 requires huggingface-hub<2.0 ... but you have
  huggingface-hub 2.8.0`。`setup_colab.sh` 已把 `datasets` 升到 `>=5.2` 并显式安装
  `huggingface-hub>=2.4,<3`，一次安装即可无冲突。

- torchvision 0.26 移除了 `io.read_video`，项目统一用 `eva-decord` 解码视频（代码里已默认
  `FORCE_QWENVL_VIDEO_READER=decord`）。
- 训练脚本已设置 `use_kernels=False`，避免 transformers 5.x 自动拉取需要 triton 的 liger kernel。
- 已在本地验证 `eva-decord` 有 Linux cp312 与 cp313 轮子（`libdecord.so`），
  Colab 当前（Python 3.13）可直接安装。

## 2. 数据方案（v2，已在本地生成逻辑，Colab 内可重新生成）

- 每任务 400 条，共 **1600 条**：train 1360 / val 120 / test 120（按任务分层 85/7.5/7.5）。
- 复杂度较 v1 提升：
  - 结构化决策：干扰项与目标共享颜色或形状；加入移动遮挡条与纹理背景；去掉标题文字。
  - 多选问答：6 个图形、6 种题型（含第二个/最后一个的颜色、第三个的形状）；画面无序号/颜色文字。
  - 内容审核：去掉关键词文字，改用画面场景（房子/太阳=安全、红色爆裂=暴力、橙色信封=垃圾、人物+证件=隐私）；
    违规可能延迟到视频中段才出现。
  - 推荐排序：候选项逐项轮播、显示顺序打乱，支持 6 种排序规则（升/降序）。
- 独立评分集 `data/eval_set/eval.jsonl`（160 条，种子 777，带 `eval_` 前缀）同样用 v2 生成，与训练集不重叠。
- 生成数据约 1600 个 mp4，38 MB 左右，Colab 磁盘可轻松容纳；如已 clone 仓库后本地无数据，直接运行生成命令即可。

## 3. Colab 训练配置（`configs/train_colab.yaml`）

默认按 **L4（22.5GB，实测可用）** 配置；A100 40GB 显存更宽裕，可在快捷设置格改大 batch。

| 项 | 本地 16GB | Colab 默认（L4 安全） | A100 40GB 可尝试 | 说明 |
|---|---|---|---|---|
| batch / 梯度累积 | 1 × 8 | **2 × 8** | 4 × 4 | 有效 batch 均为 16 |
| eval batch | 1 | **1** | 2 | 验证 120 条 |
| eval/save 间隔 | 20 步 | **25 步** | 25 步 | 1360/2/8=85 步/epoch，3 epoch≈255 步 |
| save_total_limit | 3 | **2** | 2 | checkpoint 约 120MB/个，减少 Drive 占用 |
| 像素预算 | 200704–401408 | 不变 | 不变 | 与本地结果可比；OOM 时降 `max_pixels` 或 batch |
| 早停 | 6 次验证不改善 | 不变 | 不变 | 同时带学习率平台衰减（连续 3 次不改善 ×0.5） |
| 最佳权重 | `final` 自动取验证最优 | 不变 | 不变 | 避免最后一轮过拟合 |

实际耗时以 Colab 首次运行日志为准；L4 单卡算力与本地 5060 Ti 接近，但 22.5GB 显存可开更大
batch、数据中心卡性能更稳定，总体预计比本地快约 1–2 倍（不是数量级提升）。

## 4. 断线续训（Colab 关键）

- 训练脚本新增 `--resume`：
  - 自动查找 `outputs/qwen2.5-vl-3b-lora-v2/checkpoint-<step>` 中步数最大的一个；
  - 加载 LoRA adapter 权重 + `train_state.pt`（优化器、调度器、早停计数、LR 缩放、已用时间）；
  - 跳过该 checkpoint 之前已经消费过的数据批次，从下一步继续。
- 每个 checkpoint 目录包含 `train_state.pt`；每个 epoch 结束也会保存一份。
- 设置环境变量 `QVD_DRIVE_SYNC_DIR=/content/drive/MyDrive/qwen-video-decision/checkpoints`
  （或把 `train_colab.yaml` 的 `drive_sync_dir` 改成该路径），每次保存会自动同步到 Drive，
  并在 Drive 端只保留最近 2 个 checkpoint，节省配额。
- 建议：Colab 运行时“空闲断开”调到最长；训练期间不要关闭浏览器标签页。

## 4.1 Google Drive 对接（保存训练成果）

训练配置 `configs/train_colab.yaml` 已默认写入：

```yaml
train:
  drive_sync_dir: /content/drive/MyDrive/qwen-video-decision/checkpoints
```

工作方式：

| 时机 | 同步内容 |
|---|---|
| 每次验证改善 | `best/`（最佳 LoRA 权重） |
| 每个 eval/save 步 | `checkpoint-<step>/`（含 adapter + `train_state.pt`） |
| 每次状态更新 | `state.json`（进度/loss） |
| 训练结束 | `final/`（最佳权重导出）、`train_log.jsonl`、`state.json` |

> 每个训练按 `output_dir` 最后一段目录名在 Drive 上单独建子目录
> （如 `checkpoints/qwen2.5-vl-3b-lora-v2/`、`results/qwen2.5-vl-3b-lora-v2/`），
> 改 `output_dir` 开新实验时不会和旧训练混在一起，也不会误恢复旧训练的 checkpoint。

- Drive 端自动维护 `_drive_manifest.json`，记录已保存的文件/目录、大小、更新时间，可随时核对成果是否落盘。
- Drive 端只保留最近 `save_total_limit`（默认 2）个 checkpoint，避免配额膨胀。
- **断线续训**：Colab 重启后本地 `outputs/` 为空时，`--resume` 会自动从 Drive 把最新 checkpoint、
  `train_log.jsonl`、`state.json` 拷回本地，再继续训练；若本地已有 checkpoint，则直接用本地的。
- **保存最终成果到 Drive**：Notebook 的导出格会运行
  `python -m qwen_video_decision.export_to_drive --run-dir outputs/qwen2.5-vl-3b-lora-v2 --drive-dir /content/drive/MyDrive/qwen-video-decision/results/qwen2.5-vl-3b-lora-v2 --reports reports/eval_lora_colab.json reports/data_report.md`，
  把 `final/`、`best/`、日志、评测报告复制到 Drive 的 `results/<运行名>/` 目录，并打包成
  `qwen_video_decision_results.zip` 供下载；同时写出 `_export_manifest.json` 记录导出清单和大小。
- 想下载到本地：直接 `files.download("/content/drive/MyDrive/qwen-video-decision/results/qwen2.5-vl-3b-lora-v2/qwen_video_decision_results.zip")`，
  或到 Google Drive 网页端 `MyDrive/qwen-video-decision/` 查看。

## 4.2 一键同步代码 / 依赖 / 数据（Notebook 中的「一键同步」格）

代码推送到 GitHub 后，Colab 里**只需要重新运行「一键同步」这一格**（`python -u -m qwen_video_decision.colab_sync`），
它会依次处理三件事，且每步都是幂等的：

| 步骤 | 何时执行 | 做什么 |
|---|---|---|
| 1. 代码 | 每次都执行 | 丢弃受控文件的本地改动（`configs/train_colab.yaml` 等），`git pull --ff-only` 拉取 `main`，打印旧/新提交与变更文件列表，并自动重新套用保存的 `OVERRIDES` |
| 2. 依赖 | 仅当 `scripts/setup_colab.sh` / `pyproject.toml` 变化或关键包导入失败 | 运行 `bash scripts/setup_colab.sh`；否则 1 秒内跳过 |
| 3. 数据 | 仅当 `configs/data.yaml`、`configs/eval_set.yaml` 或生成器/校验器代码变化，或数据文件缺失 | 优先从 Drive 的 `data_cache/qvd-data-<指纹>.zip` 恢复；否则本地重新生成（视频 + 划分 + 独立评分集）并缓存到 Drive |

- 同步状态保存在仓库根目录的 `.colab_state.json`（已 gitignore），记录依赖/数据指纹，所以重复运行很快。
- 快捷设置格的 `OVERRIDES` 会同时保存到 `configs/train_colab.overrides.json`（已 gitignore）；
  `colab_sync` 拉取代码后会把它重新写回 `configs/train_colab.yaml`，所以**不用重新填参数**。
- 数据缓存：`MyDrive/qwen-video-decision/data_cache/qvd-data-<指纹>.zip`（约 43MB），Drive 端最多保留 2 份。
- 常用开关：`--no-deps`（跳过依赖检查）、`--no-data`（跳过数据）、`--force-deps`（强制重装）、
  `--force-data`（强制重建数据）、`--no-pull`（只检查本地）。
- 训练产物（checkpoint/best/final/日志）仍由训练脚本自动同步到 Drive，`--resume` 会从 Drive 恢复，不受影响。

## 5. 训练设置快捷修改（Notebook 中的 `OVERRIDES` 代码格）

Notebook 中“## 训练设置快捷修改”下面的一格是给非开发者用的：只改 `OVERRIDES` 里的数字，
运行后会把值写回 `configs/train_colab.yaml`，并打印生效配置、有效 batch、每 epoch 步数、
总步数、验证次数和“本次改动了哪些项”。

| 想做什么 | 改哪个键 |
|---|---|
| 先快速跑通/看效果 | `num_train_epochs: 1` |
| L4 OOM | `per_device_train_batch_size: 1`，同时 `gradient_accumulation_steps: 16`（有效 batch 保持 16） |
| A100 40GB 想更快 | `per_device_train_batch_size: 4`，`gradient_accumulation_steps: 4`，可试 `per_device_eval_batch_size: 2` |
| 省显存/提速 | `max_pixels: 200704`（每帧分辨率减半）、`fps: 1.0` 或 `max_video_frames: 12` |
| 验证/保存更频繁 | `eval_steps: 10`（同时 `save_total_limit` 别太大，Drive 占用会涨） |
| 换新实验、不覆盖旧结果 | `output_dir: outputs/qwen2.5-vl-3b-lora-v3`（评测、导出、下载、Drive 目录会自动跟随） |
| 从零重训（不用续训） | 换新 `output_dir`（推荐）；或 `resume: False`（会覆盖同名目录） |
| 调整心跳汇报间隔 | `heartbeat_first_seconds: 60`（首次心跳延迟，默认 60 秒就先报一次）、`heartbeat_seconds: 300`（之后每 5 分钟一次；改小如 60 更频繁，0=关闭） |
| 不把 checkpoint 存 Drive | 把 `train_colab.yaml` 的 `drive_sync_dir` 改成 `null` 或删掉该行 |

### 切换到 Qwen4-35B-A3B

`OVERRIDES` 现在由 `MODEL_PRESET` 展开，预设为 `qwen2.5-vl-3b`（当前测试）与
`qwen4-35b-a3b-fp8`（Qwen4 35B）。切到 Qwen4 时：

1. 把 `MODEL_PRESET` 改成 `"qwen4-35b-a3b-fp8"`（会自动写入 `model.base=Qwen/Qwen4-35B-A3B-FP8`、
   `quantization=fp8` 和含 GatedDeltaNet 层的 `lora_target_modules`）；
2. 把 `output_dir` 改成新目录名（如 `outputs/qwen4-35b-a3b-lora-v1`），避免与 3B 实验混用；
3. 运行时必须是 **sm89+ 大显存 GPU**（H100 80GB / RTX PRO 6000 96GB 等）。Colab L4 22.5GB 与
   A100 40GB 放不下 FP8 35B（A100 还会被反量化回 bf16），本机 16GB 更不行；
4. 评测格会自动读取 `configs/train_colab.yaml` 的 `model.base` 和 `quantization`，无需手改。

完整说明（参数体量、FP8/4-bit 路线、已做验证与限制）见 [qwen4_guide.md](qwen4_guide.md)。

**续训注意**：已有 checkpoint 时继续训练，不要改 `per_device_train_batch_size`、
`gradient_accumulation_steps`、`learning_rate`（优化器状态和学习率调度与它们绑定），
否则请换新 `output_dir` 从头训练；`num_train_epochs`、`eval_steps`、`logging_steps` 可安全调整。

## 6. 操作步骤（Notebook：`scripts/colab_train.ipynb`）

> **重要：不要每次更新都重新上传 Notebook。** Colab 的「上传」是打开一份新副本、新开会话，
> 不是覆盖当前会话。代码更新后，在当前会话运行「一键同步」格（`git pull`）即可，Notebook 不用换。
> 只有第一次使用，或本 Notebook 的单元格结构/说明有变化时，才重新上传一次。
> 已经上传过的 Notebook 也可在 Colab 里 `File → Save a copy in Drive` 保存一份到 Drive，
> 以后从 Drive 打开（双击）继续用同一个文件；断线后重新打开并连接运行时，代码/数据/训练进度
> 都会由「一键同步」和 `--resume` 自动恢复。

1. 上传 notebook 到 Colab，运行时选 **L4** 或 **A100 40GB**。
2. 第 1 格：检查 GPU、挂载 Drive（带 3 次重试；失败会提示，训练仍可继续）。
3. 第 3 格（**一键同步**）：首次自动克隆仓库，之后每次运行都会拉取最新代码、按需更新依赖、恢复/重建数据。
4. 第 5 格（训练设置快捷修改）：按需改 `OVERRIDES` 并运行，预览生效配置；它会把设置保存到 `configs/train_colab.overrides.json`。
5. 第 6 格：开始/继续训练（带 `--resume` 和 Drive 同步）。
6. 断线或代码更新后：重新执行第 1 格（挂载 Drive）和第 3 格（一键同步），再运行第 5、6 格；训练会从 Drive 最新 checkpoint 自动续训。
7. 训练完运行第 8 格「训练效果测试」：LoRA 评测 + 基座对比 + 错题分析 + 验证曲线（见 6.1）。
8. 再依次运行导出格（第 9 格）、下载格（第 10 格）。

## 6.1 训练效果测试（Notebook「训练效果测试」格 + `eval_report` 模块）

训练结束后运行这一格，会对**独立评分集** `data/eval_set/eval.jsonl`（160 条，种子 777，与训练数据不重叠）
做三件事：

1. **LoRA 评测**：`python -u -m qwen_video_decision.evaluate --split data/eval_set/eval.jsonl --model Qwen/Qwen2.5-VL-3B-Instruct --adapter outputs/<运行名>/final --output reports/eval_lora_colab.json --save-predictions reports/predictions_lora_colab.jsonl`
2. **基座对比**：同一命令不带 `--adapter`，输出 `reports/eval_base_colab.json` 与 `reports/predictions_base_colab.jsonl`（不想等可把格里的 `EVAL_BASE` 改成 `False`）
3. **离线报告**（`python -u -m qwen_video_decision.eval_report ...`，几秒钟）：
   - `compare`：基座 vs LoRA 总体与分任务对比 → `reports/eval_comparison_colab.md` / `.json`
   - `errors`：错题按任务、题型（`question_type`）、排序规则（`rule`）、审核类别、遮挡情况细分 + 错题示例 → `reports/error_analysis_colab.md`
   - `curve`：从 `outputs/<运行名>/train_log.jsonl` 提取 `val_loss` 曲线 → `reports/val_curve_colab.md`

常用指标：

| 指标 | 含义 |
|---|---|
| accuracy / macro_accuracy | 全部样本微平均 / 四任务等权平均准确率 |
| schema_valid_rate / parse_error_rate | 输出 JSON 通过结构校验的比例 / 无法解析的比例 |
| 结构化决策 | color + shape + position 全对才算对；报告另有各字段准确率 |
| 多选问答 | 选项字母一致；错题分析会按 `first_color / last_shape / count_shape ...` 细分 |
| 内容审核 | verdict 与 category 同时正确；按 `safe / violence / spam / privacy` 细分 |
| 推荐排序 | 完整排序列表完全一致；另有 top1、NDCG@3/@4、Kendall τ；按 `price_asc / rating_desc ...` 细分 |

注意：

- `final/` 默认复制自验证最优的 `best/`，所以评测 `final` 就是评最优权重；想对比某个中间 checkpoint，
  把 `--adapter` 改成 `outputs/<运行名>/checkpoint-<步数>` 即可。
- **旧版 `reports/eval_comparison.md`（0.9062）是 v1 数据的历史结果**（960 条训练样本、旧版评分集内容），
  不能当作 v2 的基准；v2 训练完请以 `reports/eval_*_colab.md` 为准。
- 离线复算报告（不需要 GPU）：先 `git pull` 到最新代码，然后
  `python -u -m qwen_video_decision.eval_report errors --split data/eval_set/eval.jsonl --predictions reports/predictions_lora_colab.jsonl --out-md reports/error_analysis_colab.md`，
  `compare`、`curve` 同理。

## 7. 常见问题与调参

- **每次上传 Notebook 都会新开会话，怎么更新？**
  Colab 没有「覆盖当前会话」的上传：上传 = 新文件 + 新运行时。正确做法是**只上传一次**，
  之后代码变更都在当前会话运行「一键同步」格（`python -u -m qwen_video_decision.colab_sync`，
  内部 `git pull` 仓库代码）。如果想保留 Notebook 本身，在 Colab 用
  `File → Save a copy in Drive` 存到 Drive，下次从 Drive 打开；旧会话的本地 `outputs/` 会丢，
  但 checkpoint 和 `state.json` 都在 Drive 上，`--resume` 会自动恢复，训练不丢进度。
- **`[Errno 2] No such file or directory: '/content/Qwen4-Video-Decision'` / `fatal: not a git repository`**：
  仓库名是 `Qwen-Video-Decision`，直接 `git clone` 默认会建 `/content/Qwen-Video-Decision`，和 Notebook
  使用的 `/content/Qwen4-Video-Decision` 不一致。新版克隆格已显式指定目录；如果你用的是旧版 Notebook，
  把克隆格改成 `git clone https://github.com/2lifetop/Qwen-Video-Decision.git /content/Qwen4-Video-Decision`
  即可（注意不要再用 `rm -rf` 删整个仓库目录，以免误删本地 `outputs/`）。
- **`datasets 5.0.1 requires huggingface-hub<2.0 ... but you have huggingface-hub 2.8.0`**：
  Colab 预装 datasets 与 transformers 5.x 的 hub 版本要求冲突。新版 `scripts/setup_colab.sh` 已加入
  `datasets>=5.2` 修复；重新执行克隆格（会 `git pull` 最新代码）后再跑装包格即可。
  也可以手动运行：`pip install -U "datasets>=5.2" "huggingface-hub>=2.4,<3"`。
- **训练看起来“没进度”/ 需要实时监控**：训练脚本现在有**后台心跳线程**，即使单个微批很慢或卡住，
  也会滚动打印进度汇总。**节奏：首次约 60 秒后先报一次（避免开头白等），之后每 300 秒 = 5 分钟一次**；
  模型加载/下载阶段同样按这个节奏报“阶段=加载模型/下载权重”。形如：
  ```
  [心跳 18:43:42] 阶段=训练（微批前向/反向） | epoch 1/3 | 优化步 3/255 (1.2%) | 微批 21/1360 (累积 5/8) | loss=0.6123 | 已用 6.2 分钟 | 预计剩余 48.5 分钟（19:32 左右） | 最近微批 42.1s | GPU 20.8/22.5GB 利用率 97%
  ```
  - **预计剩余时间 / 预计完成时刻**：基于最近 10 个微批的平均耗时 × 剩余微批数自动滚动更新，
    在**第一个优化步完成之前**（刚跑完第一个微批）就能给出预估，不再等到有 step 才显示 `?`；
    还没有任何微批数据时显示 `?`，一旦有微批耗时立即生效。每个优化步的 `[step ...]` 行也会带
    `预计剩余 x 分钟（约 HH:MM 完成）`。写入 `state.json` 的字段为 `eta_s`、`eta_basis`
    （`micro` = 按微批耗时估算、`step` = 按步速估算、`done` = 已结束）和 `eta_at`（预计完成时刻）。
  - 心跳节奏可用快捷设置调整：`heartbeat_first_seconds`（默认 60）和 `heartbeat_seconds`（默认 300），
    分别写入环境变量 `QVD_HEARTBEAT_FIRST_SECONDS` / `QVD_HEARTBEAT_SECONDS`；`heartbeat_seconds: 0` 关闭心跳。
  - 阶段会显示：`加载模型/下载权重`、`训练（微批前向/反向）`、`训练（优化步）`、`验证中`、`保存 checkpoint`、`导出 final`
  - 另外每个**微批**打印 `[train] ... 累积 k/8 | loss ... | 本微批耗时`，每个**优化步**打印
    `[step n/255 1.2%] loss ... | lr ... | 已用 | 预计剩余 | GPU`，验证/保存时打印 `[save] ...`
  - 心跳同时写入 `outputs/<运行名>/train_log.jsonl`（`"heartbeat": true`）和 `state.json`（含
    `phase / micro / micro_total / pending / eta_s / eta_basis / eta_at / heartbeat_first_s / heartbeat_interval_s / gpu_used_gb / gpu_util_pct / updated_at`），
    也会同步到 Google Drive，可在 Colab 外查看
  - **Colab 里子进程输出默认不会实时出现在单元格**（`python -u` / `flush=True` 也没用，因为
    `subprocess.run` 不会把子进程 stdout 实时转发到单元格）。新版 Notebook 的同步/训练/评测/导出格
    统一调用 `qwen_video_decision.console.run_stream()`（`subprocess.Popen` 逐行读取 +
    父进程 `print(flush=True)`），每行同时追加到 `reports/colab_console.log`；子进程超过 60 秒
    没有新输出时还会打印一行
    `[watch HH:MM:SS] 子进程仍在运行 | 已用 x 分钟 | 已 N 秒无新输出 | 最近一行: ...`，
    所以哪怕模型下载/首个微批很慢，也一直能看到“还在跑”。
  - 这次改的是**Notebook 单元格代码**（不是纯训练脚本），旧会话里的训练格仍是
    `subprocess.run(cmd, check=True)`，**必须重新上传一次新版 Notebook**（或把旧训练格整体替换成
    新版训练格代码）才能实时看到输出；之后纯代码更新只需「一键同步」。若在旧会话里运行，重新上传前
    可先用临时单元格 `!tail -n 20 outputs/<运行名>/train_log.jsonl` 或查看 Drive 上 `state.json` 确认进度。
  - 也可以在另一个临时单元格里查看进度：
    `!tail -n 20 reports/colab_console.log` 或 `!cat outputs/qwen2.5-vl-3b-lora-v2/state.json`
    （Drive 上 `checkpoints/<运行名>/state.json` 也会持续更新）。
  - 首次运行要下载约 6GB 模型并加载到 GPU（显存涨到 20GB 左右属正常）
- **OOM**：把 `per_device_train_batch_size` 降到 1（`gradient_accumulation_steps` 改 16 保持有效 batch），
  或把 `max_pixels` 从 401408 降到 200704。
- **速度慢/显存利用率低**：`dataloader_num_workers` 可提到 4；确认 GPU 是 A100 而非 T4（Colab 免费版可能给 T4，
  T4 不支持 bf16，需要把 `dtype`/`bf16` 改为 float16）。
- **想先看效果**：把 `num_train_epochs` 改成 1，先跑约 85 步验证链路，再决定是否加轮数。
- **继续本地训练**：本地仍用 `configs/train.yaml`（16GB 配置），与 Colab 配置互不影响。
