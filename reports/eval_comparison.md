# 独立评分集评测报告（基座 vs LoRA）

- 评分集：`data/eval_set/eval.jsonl`，共 **160 条**（四类任务各 40 条），视频在 `data/eval_videos/`
- 生成种子：`777`（训练/验证/测试用的是种子 `42`，且样本 id 带 `eval_` 前缀，**与训练数据完全不重叠**）
- 评测模型：`Qwen/Qwen2.5-VL-3B-Instruct`
  - 基座：未加载 LoRA
  - LoRA：`outputs/qwen2.5-vl-3b-lora/final`（训练 1 epoch / 40 步）
- 推理参数：`fps=2.0`、`max_frames=16`、`max_new_tokens=256`、贪心解码

## 总体对比

| 指标 | 基座 | LoRA | 变化 |
|---|---:|---:|---:|
| 准确率（全部样本） | 0.3500 | **0.7812** | **+0.4313** |
| JSON 格式合法率（schema_valid_rate） | 0.3500 | **1.0000** | **+0.6500** |
| 解析失败率 | 0.0000 | 0.0000 | 0 |
| 四任务宏平均准确率 | 0.3500 | 0.7812 | +0.4313 |

## 分任务对比

| 任务 | 基座准确率 | LoRA 准确率 | 变化 | 说明 |
|---|---:|---:|---:|---|
| 结构化决策 structured_decision | 0.4000 | **0.9500** | +0.5500 | color/shape 全对，position 0.95 |
| 多选问答 multiple_choice | 0.0000 | **0.4750** | +0.4750 | 仍是弱项，见下方错误分析 |
| 内容审核 content_review | 1.0000 | 1.0000 | 0 | 基座已能靠画面文字关键词答对（捷径） |
| 推荐排序 recommendation_ranking | 0.0000 | **0.7000** | +0.7000 | top1 0.975、NDCG@4 0.994、Kendall τ 0.883 |

LoRA 分任务详细指标（来自 `reports/eval_lora.json`）：

- structured_decision：target_exact 0.95，color 1.0，shape 1.0，position 0.95
- content_review：verdict 1.0，category 1.0，joint 1.0
- recommendation_ranking：exact_match 0.70，top1 0.975，ndcg@3 0.9795，ndcg@4 0.9939，kendall_tau 0.8833

## 错误分析（LoRA 共答错 35 / 160 条）

| 任务 | 错题数 | 细分 |
|---|---:|---|
| multiple_choice | 21 | last_shape 错 15/23、count_shape 错 4/7、first_color 错 2/10 |
| recommendation_ranking | 12 | rating_desc 5、distance_asc 5、price_asc 2；多为相邻两项顺序颠倒 |
| structured_decision | 2 | 位置判断错误 |

结论：
- **LoRA 的主要收益是格式对齐**（JSON 合法率 0.35 → 1.0）和四类任务的字段级正确率。
- **多选问答的"最后出现形状"是明显短板**（23 条错 15 条），说明 1 个 epoch 后模型对"时间顺序/最后一帧"的时序理解还很弱。
- **排序任务**大部分能排对，错的多是相邻名次互换（所以 top1/NDCG 很高，exact_match 只有 0.70）。

## 关于过拟合

本次只训练了 1 个 epoch，训练集 loss 0.0714、验证集 loss 0.0875，两者接近且都很低；
在独立评分集上仍有 0.78 准确率，**没有看到过拟合迹象**，但也**不足以判断趋势**。
要观察过拟合，需要多 epoch + 更频繁的验证（例如 3 epoch、每 5 步验证一次），看验证 loss 是否先降后升。

## 复现命令

```powershell
$env:PYTHONPATH = "src"
# 1. 生成独立评分集（可重复执行，会覆盖）
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set build

# 2. 基座 vs LoRA 对比评测（约 15 分钟）
.venv\Scripts\python.exe -m qwen_video_decision.make_eval_set compare --adapter outputs/qwen2.5-vl-3b-lora/final
```

产物：`reports/eval_base.json`、`reports/eval_lora.json`、`reports/eval_comparison.json`、
`reports/predictions_base.jsonl`、`reports/predictions_lora.jsonl`。
