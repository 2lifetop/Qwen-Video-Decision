# Qwen4-Video-Decision

面向 Qwen 系列模型（默认 **Qwen2.5-VL-3B-Instruct**）的**原生视频输入决策模型**训练项目：
- 四类任务：结构化决策、多选问答、内容审核判定、推荐排序
- 合成视频数据生成 → 校验 → 分层划分 → LoRA SFT → 推理验证

## 目录结构

```
configs/            data.yaml（数据生成）、train.yaml（训练超参）
prompts/            decision_system.txt（系统提示）、decision_schema.json（输出 schema）
src/qwen_video_decision/
  schema.py         样本结构与校验
  render.py         绘图原语与 mp4 写入
  generate_data.py  合成视频 + 标注数据生成
  validate_data.py  校验、分层划分、统计报告
  vlm.py            Qwen2.5-VL 输入编码（视频解码帧张量 → processor）
  train.py          Qwen2.5-VL-3B LoRA SFT
  infer.py          单条推理/冒烟验证
  evaluate.py       测试集离线评测（四类任务指标 + NDCG）
  teacher_label.py  教师模型标注脚手架（真实视频扩展用）
data/
  videos/           生成的 mp4（gitignore）
  generated/        每任务一个 jsonl + summary.json
  splits/           train.jsonl / val.jsonl / test.jsonl
reports/            data_report.md、previews/、eval_report.json
docs/               data_card.md、roadmap.md
tests/              test_schema.py（unittest）
outputs/            LoRA 权重与训练日志（gitignore）
scripts/            generate_data.ps1、train.ps1 一键脚本
```

## 快速开始

```powershell
# 1. 安装依赖（uv，Python 3.12，PyTorch cu128）
uv sync --python 3.12

# 2. 生成数据 + 校验 + 划分 + 报告
.\scripts\generate_data.ps1

# 3. 训练（首次会下载 Qwen2.5-VL-3B-Instruct 权重）
.\scripts\train.ps1

# 4. 推理冒烟测试
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m qwen_video_decision.infer `
  --video data/videos/structured_decision_0000.mp4 `
  --instruction "请找出画面中蓝色的三角形，并输出它所在的位置。" `
  --adapter outputs/qwen2.5-vl-3b-lora/final

# 5. 测试集评测（可直接对 LoRA 权重推理并输出报告）
.venv\Scripts\python.exe -m qwen_video_decision.evaluate `
  --adapter outputs/qwen2.5-vl-3b-lora/final

# 6. 独立评分集：生成 + 基座 vs LoRA 对比（报告见 reports/eval_comparison.md）
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set build
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set compare `
  --adapter outputs/qwen2.5-vl-3b-lora/final

# 7. 训练进度监控页面（浏览器打开 http://127.0.0.1:8765/）
.venv\Scripts\python.exe -m qwen_video_decision.dashboard --open

# 8. 单元测试
.venv\Scripts\python.exe -m unittest discover -s tests
```

## 长视频 / 长上下文推理（与训练解耦）

模型原生上下文上限是 **128000 token**（`max_position_embeddings`），训练仍按 16GB 显存配置
（`max_video_frames: 16`、`fps: 2.0`），推理可单独放开：

```powershell
# 自动把 24 分钟视频装进 128K 上下文（先缩每帧像素，再降帧数）
.venv\Scripts\python.exe -m qwen_video_decision.infer `
  --video path\to\24min_anime.mp4 --instruction "总结这一集的主要剧情。" --fps 1.0

# 只看预算方案，不加载模型
.venv\Scripts\python.exe -m qwen_video_decision.infer `
  --video reports\smoke\long_test_60s.mp4 --instruction test --duration 1440 --fps 1.0 --plan-only
```

规划结果（24 分钟 = 1440 秒）：1 fps → 1440 帧、每帧约 136416 像素（约 252×476）、估算总 token 127328；
0.5 fps → 720 帧、每帧约 273616 像素；2 fps → 2880 帧、每帧约 68208 像素。规划器会保证总 token 不超过
`--max-context-tokens`（默认 128000）。

> 重要：**上下文上限 ≠ 显存上限**。16GB 卡在 bf16 推理下约 3–4K token 就接近上限，7K token 会 OOM。
> 要真正跑 128K 长视频，需要更大显存（或 vLLM / 量化推理）。OOM 时 `infer.py` 会给出明确提示。
> 训练配置 `configs/train.yaml` 未做任何改动。

> 兼容性说明：本机环境为 torch 2.11.0+cu128 / torchvision 0.26 / transformers 5.27。
> torchvision 0.26 移除了 `io.read_video`，项目通过 `eva-decord` + `FORCE_QWENVL_VIDEO_READER=decord`
> 由 `qwen_vl_utils` 解码视频（代码中已默认设置）；视频以解码后的帧张量 + `do_sample_frames=False`
> 传入 processor（见 `src/qwen_video_decision/vlm.py`），以适配 transformers 5.x 的校验规则。

## 数据格式（JSONL，一行一条）

```json
{
  "id": "structured_decision_0000",
  "task": "structured_decision",
  "video": "data/videos/structured_decision_0000.mp4",
  "instruction": "请找出画面中蓝色的圆形，并输出它所在的位置。",
  "answer": {
    "task": "structured_decision",
    "decision": "select",
    "target": {"color": "blue", "shape": "circle", "position": "center"},
    "confidence": 0.91,
    "reason": "画面center位置有一个蓝色的circle，与指令匹配。"
  },
  "meta": {"source": "synthetic", "group": "structured_decision_0000", "n_frames": 14, "objects": []}
}
```

四类任务的 `answer` 额外字段见 `prompts/decision_schema.json` 与 `prompts/decision_system.txt`。

## 数据生成说明（合成数据 v1）

| 任务 | 视频内容 | 问题类型 | 标签 |
|---|---|---|---|
| structured_decision | 3 个不同位置/颜色/形状的图形（带轻微上下摆动） | 按颜色+形状定位目标 | `decision=select` + `target{color,shape,position}` |
| multiple_choice | 4 个图形依次出现（每个 1 帧，共 4 帧，保证计数与画面一致） | 数量统计 / 最后形状 / 首个颜色 | `answer=A/B/C/D` |
| content_review | 图标 + 关键词（SAFE/VIOLENCE/SPAM/PRIVACY）+ 进度条 | 审核判定 | `verdict` + `category` |
| recommendation_ranking | 4 个候选项（价格/评分/距离）逐行高亮 | 按指定规则排序 | `ranking=[id,...]` |

参数在 `configs/data.yaml` 调整（`per_task`、`seed`、分辨率、帧数、划分比例）。

> 注意：合成画面中颜色/形状/关键词/数值均显式可见，模型可通过 OCR/颜色捷径拿到高分，
> 该数据用于验证训练链路与格式对齐，不代表真实视频理解能力。详见 `docs/data_card.md`。

## 训练说明

- 基座：`Qwen/Qwen2.5-VL-3B-Instruct`，`bfloat16` + `sdpa` + 梯度检查点
- LoRA：r=16，alpha=32，作用于语言层注意力与 MLP 投影（`q/k/v/o/gate/up/down`）
- 原生视频输入：训练样本通过 `qwen_vl_utils.process_vision_info` 解码 mp4（decord），以帧张量 + `video_metadata` 传入 processor；`fps=2.0`、`max_frames=16`
- 16 GB 显存下：batch=1，梯度累积=8，`max_pixels=401408`（若 OOM 可下调 `configs/train.yaml` 中 `max_pixels` / `max_video_frames` 或 `lora.r`）
- 仅对 assistant 回答部分计算 loss（prompt 部分 label 置 -100）

## 后续可扩展

- 用教师模型（如本地 Qwen3.8-27B）对真实视频抽帧做标注，替换/混入合成数据
- 增加更贴近业务的审核类别与排序规则
- 评测脚本：在 `test.jsonl` 上计算结构化字段准确率、选择题准确率、排序 NDCG
