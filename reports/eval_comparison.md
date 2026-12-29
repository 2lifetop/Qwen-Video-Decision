# 独立评分集评测报告（基座 vs 正式 LoRA）

- 评分集：`data/eval_set/eval.jsonl`，共 **160 条**（四类任务各 40 条），视频在 `data/eval_videos/`
- 生成种子：`777`（训练/验证/测试用种子 `42`，样本 id 带 `eval_` 前缀，**与训练数据完全不重叠**）
- 评测模型：`Qwen/Qwen2.5-VL-3B-Instruct`
  - 基座：未加载 LoRA
  - 正式 LoRA：`outputs/qwen2.5-vl-3b-lora/final`（3 epoch / 360 步 / 960 条训练样本）
  - 对比参考：第一轮 1 epoch / 40 步 / 320 条训练样本的 LoRA
- 推理参数：`fps=2.0`、`max_frames=16`、`max_new_tokens=256`、贪心解码

## 总体对比

| 指标 | 基座 | 1-epoch LoRA | 正式 LoRA（3 epoch） |
|---|---:|---:|---:|
| 准确率（全部样本） | 0.3500 | 0.7812 | **0.9062** |
| JSON 格式合法率 | 0.3500 | 1.0000 | **1.0000** |
| 解析失败率 | 0.0000 | 0.0000 | 0.0000 |
| 四任务宏平均准确率 | 0.3500 | 0.7812 | **0.9062** |

## 分任务对比

| 任务 | 基座 | 1-epoch LoRA | 正式 LoRA | 说明 |
|---|---:|---:|---:|---|
| 结构化决策 | 0.4000 | 0.9500 | **0.9750** | color/shape 全对，position 0.975 |
| 多选问答 | 0.0000 | 0.4750 | **0.6750** | 仍是弱项（13/40 错） |
| 内容审核 | 1.0000 | 1.0000 | **1.0000** | 基座即可靠画面关键词答对（捷径） |
| 推荐排序 | 0.0000 | 0.7000 | **0.9750** | top1 1.0、NDCG@4 0.9996、Kendall τ 0.9917 |

正式 LoRA 分任务详细指标（`reports/eval_lora.json`）：

- structured_decision：target_exact 0.975，color 1.0，shape 1.0，position 0.975
- content_review：verdict 1.0，category 1.0，joint 1.0
- recommendation_ranking：exact_match 0.975，top1 1.0，ndcg@3 0.9995，ndcg@4 0.9996，kendall_tau 0.9917

## 错误分析（正式 LoRA 共错 15 / 160 条）

| 任务 | 错题数 |
|---|---:|
| multiple_choice | 13 |
| recommendation_ranking | 1 |
| structured_decision | 1 |

多选问答仍是主要短板，尤其是需要判断时间顺序的题型。

## 过拟合判断

验证 loss 曲线（每 20 步验证一次）：

| 步数 | 20 | 40 | 60 | 100 | 140 | 180 | 220 | 260 | 300 | 340 | 360 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val_loss | 0.1983 | 0.0757 | 0.0659 | 0.0630 | 0.0613 | 0.0605 | 0.0607 | 0.0602 | 0.0603 | 0.0600 | 0.0600 |

验证 loss 从 0.198 快速下降到 0.060 后进入平台期，最后 200 步基本持平，**没有出现先降后升的过拟合迹象**；
独立评分集准确率 0.9062，说明模型确实在泛化而不是死记训练集。

## 复现命令

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set build
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set compare --adapter outputs/qwen2.5-vl-3b-lora/final
```

产物：`reports/eval_base.json`、`reports/eval_lora.json`、`reports/eval_comparison.json`、
`reports/predictions_base.jsonl`、`reports/predictions_lora.jsonl`。
