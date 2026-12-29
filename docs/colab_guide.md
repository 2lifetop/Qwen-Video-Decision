# Colab (A100 40GB) 训练方案

目标：把本项目迁移到 Google Colab（A100 40GB）训练 Qwen2.5-VL-3B LoRA 决策模型，
尽量利用显存、降低断线损失、并保证结果可复现。

## 1. 环境要点（最重要）

Colab 预装了与驱动匹配的 CUDA 版 PyTorch，**不要执行 `uv sync` 或重装 torch**（会浪费
数 GB 下载并可能破坏 GPU 支持）。项目已提供 `scripts/setup_colab.sh`，只安装缺失的包：

```
transformers>=5.0,<6   peft>=0.15   accelerate>=1.4   qwen-vl-utils>=0.0.14
eva-decord>=0.6.1      opencv-python-headless>=4.10  pyyaml  safetensors  einops
```

- torchvision 0.26 移除了 `io.read_video`，项目统一用 `eva-decord` 解码视频（代码里已默认
  `FORCE_QWENVL_VIDEO_READER=decord`）。
- 训练脚本已设置 `use_kernels=False`，避免 transformers 5.x 自动拉取需要 triton 的 liger kernel。
- 已在本地验证 `eva-decord` 有 Linux cp312 轮子（`libdecord.so`），Colab 可直接安装。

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

## 3. A100 40GB 训练配置（`configs/train_colab.yaml`）

| 项 | 本地 16GB | Colab A100 40GB | 说明 |
|---|---|---|---|
| batch / 梯度累积 | 1 × 8 | **4 × 4** | 有效 batch 16；显存够用，吞吐更高 |
| eval batch | 1 | 2 | 验证 120 条 |
| eval/save 间隔 | 20 步 | **25 步** | 约 1360/4/4=85 步/epoch，3 epoch≈255 步 |
| save_total_limit | 3 | **2** | checkpoint 约 120MB/个，减少 Drive 占用 |
| 像素预算 | 200704–401408 | 不变 | 与本地结果可比；OOM 时降 `max_pixels` 或 batch |
| 早停 | 6 次验证不改善 | 不变 | 同时带学习率平台衰减（连续 3 次不改善 ×0.5） |
| 最佳权重 | `final` 自动取验证最优 | 不变 | 避免最后一轮过拟合 |

预估耗时：A100 40GB 上单步（batch 4）约 3–5 秒，255 步约 **15–25 分钟**（不含数据编码），
远快于本地 16GB 的约 9 小时。实际以 Colab 首次运行日志为准。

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

- Drive 端自动维护 `_drive_manifest.json`，记录已保存的文件/目录、大小、更新时间，可随时核对成果是否落盘。
- Drive 端只保留最近 `save_total_limit`（默认 2）个 checkpoint，避免配额膨胀。
- **断线续训**：Colab 重启后本地 `outputs/` 为空时，`--resume` 会自动从 Drive 把最新 checkpoint、
  `train_log.jsonl`、`state.json` 拷回本地，再继续训练；若本地已有 checkpoint，则直接用本地的。
- **保存最终成果到 Drive**：Notebook 最后两格会运行
  `python -m qwen_video_decision.export_to_drive --run-dir outputs/qwen2.5-vl-3b-lora-v2 --drive-dir /content/drive/MyDrive/qwen-video-decision/results --reports reports/eval_lora_colab.json reports/data_report.md`，
  把 `final/`、`best/`、日志、评测报告复制到 Drive 的 `results/` 目录，并打包成
  `qwen_video_decision_results.zip` 供下载；同时写出 `_export_manifest.json` 记录导出清单和大小。
- 想下载到本地：直接 `files.download("/content/drive/MyDrive/qwen-video-decision/results/qwen_video_decision_results.zip")`，
  或到 Google Drive 网页端 `MyDrive/qwen-video-decision/` 查看。

## 5. 操作步骤（Notebook：`scripts/colab_train.ipynb`）

1. 上传 notebook 到 Colab，运行时选 **A100 40GB**。
2. 挂载 Drive（第 0 格）。
3. `git clone` 仓库（第 1 格）。
4. 运行 `bash scripts/setup_colab.sh`（第 2 格）。
5. 生成 v2 数据 + 独立评分集（第 3 格）。
6. 运行训练（第 4 格，带 `--resume` 和 Drive 同步环境变量）。
7. 断线后：重新执行第 0、1、2 格（挂载/克隆/装包），再执行第 4 格，会自动续训。
8. 训练完执行评测（第 5 格），下载结果（第 6 格）。

## 6. 常见问题与调参

- **OOM**：把 `train_colab.yaml` 的 `per_device_train_batch_size` 降到 2（梯度累积改 8 保持有效 batch），
  或把 `max_pixels` 从 401408 降到 200704。
- **速度慢/显存利用率低**：`dataloader_num_workers` 可提到 4；确认 GPU 是 A100 而非 T4（Colab 免费版可能给 T4，
  T4 不支持 bf16，需要把 `dtype`/`bf16` 改为 float16）。
- **想先看效果**：把 `num_train_epochs` 改成 1，先跑约 85 步验证链路，再决定是否加轮数。
- **继续本地训练**：本地仍用 `configs/train.yaml`（16GB 配置），与 Colab 配置互不影响。
