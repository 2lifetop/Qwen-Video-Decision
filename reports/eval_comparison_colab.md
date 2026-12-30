# 基座 vs LoRA 评测对比（独立评分集）

- 样本数: 160
- 基座模型: `Qwen/Qwen2.5-VL-3B-Instruct`（不加载 LoRA）
- LoRA adapter: `/content/Qwen4-Video-Decision/outputs/qwen2.5-vl-3b-lora-v2/final`
- 评分集: `data/eval_set/eval.jsonl`

## 总体

| 指标 | 基座 | LoRA | 提升（LoRA - 基座） |
|---|---:|---:|---:|
| 准确率（全部样本） | 0.1313 | 0.7438 | +0.6125 |
| 四任务宏平均准确率 | 0.1313 | 0.7438 | +0.6125 |
| JSON 格式合法率 | 0.2625 | 1.0000 | +0.7375 |
| 解析失败率 | 0.0000 | 0.0000 | +0.0000 |

## 分任务

| 任务 | 样本数 | 基座准确率 | LoRA 准确率 | 提升 |
|---|---:|---:|---:|---:|
| 结构化决策 (`structured_decision`) | 40 | 0.0000 | 1.0000 | +1.0000 |
| 多选问答 (`multiple_choice`) | 40 | 0.0000 | 0.5500 | +0.5500 |
| 内容审核 (`content_review`) | 40 | 0.5250 | 1.0000 | +0.4750 |
| 推荐排序 (`recommendation_ranking`) | 40 | 0.0000 | 0.4250 | +0.4250 |

- accuracy：全部样本的微平均准确率；macro_accuracy：四个任务准确率的等权平均。
- schema_valid_rate：输出 JSON 通过结构校验的比例；parse_error_rate：无法解析为 JSON 的比例。
- 各任务主指标：结构化决策 = color + shape + position 全对；多选问答 = 选项字母一致；内容审核 = verdict 与 category 同时正确；推荐排序 = 完整排序列表完全一致。
