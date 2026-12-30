# 错题分析（LoRA，独立评分集）

- 样本数: 160 | 正确: 119 | 错误: 41 | 准确率: 0.7438

## 按任务

| 任务 | 错误 / 总数 | 错误率 | 准确率 |
|---|---:|---:|---:|
| 结构化决策 (`structured_decision`) | 0 / 40 | 0.0% | 1.0000 |
| 多选问答 (`multiple_choice`) | 18 / 40 | 45.0% | 0.5500 |
| 内容审核 (`content_review`) | 0 / 40 | 0.0% | 1.0000 |
| 推荐排序 (`recommendation_ranking`) | 23 / 40 | 57.5% | 0.4250 |

## 按题型 / 排序规则 / 审核类别 / 遮挡

| 任务 | 子类型 | 错误 / 总数 | 错误率 |
|---|---|---:|---:|
| 结构化决策 | 无遮挡 | 0 / 16 | 0.0% |
| 结构化决策 | 有遮挡 | 0 / 24 | 0.0% |
| 多选问答 | count_shape | 1 / 8 | 12.5% |
| 多选问答 | first_color | 4 / 6 | 66.7% |
| 多选问答 | last_color | 1 / 6 | 16.7% |
| 多选问答 | last_shape | 5 / 10 | 50.0% |
| 多选问答 | second_color | 4 / 6 | 66.7% |
| 多选问答 | third_shape | 3 / 4 | 75.0% |
| 内容审核 | privacy | 0 / 7 | 0.0% |
| 内容审核 | safe | 0 / 12 | 0.0% |
| 内容审核 | spam | 0 / 9 | 0.0% |
| 内容审核 | violence | 0 / 12 | 0.0% |
| 推荐排序 | distance_asc | 5 / 5 | 100.0% |
| 推荐排序 | distance_desc | 5 / 7 | 71.4% |
| 推荐排序 | price_asc | 0 / 6 | 0.0% |
| 推荐排序 | price_desc | 4 / 7 | 57.1% |
| 推荐排序 | rating_asc | 4 / 5 | 80.0% |
| 推荐排序 | rating_desc | 5 / 10 | 50.0% |

## 错题示例

### 1. `eval_multiple_choice_0000` · 多选问答 · `first_color`

- 指令: 视频中第一个出现的图形是什么颜色？ A. yellow B. blue C. green D. red
- 标准答案: `{"task": "multiple_choice", "answer": "A", "confidence": 0.91, "reason": "第一个出现的图形颜色是yellow。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "D", "confidence": 0.85, "reason": "第一个出现的图形颜色是red。"}`

### 2. `eval_multiple_choice_0002` · 多选问答 · `last_shape`

- 指令: 视频中最后出现的图形是什么形状？ A. star B. square C. circle D. triangle
- 标准答案: `{"task": "multiple_choice", "answer": "B", "confidence": 0.93, "reason": "最后一个出现的图形是square。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "A", "confidence": 0.85, "reason": "最后一个出现的图形是star。"}`

### 3. `eval_multiple_choice_0011` · 多选问答 · `third_shape`

- 指令: 视频中第三个出现的图形是什么形状？ A. square B. triangle C. circle D. star
- 标准答案: `{"task": "multiple_choice", "answer": "D", "confidence": 0.82, "reason": "第三个出现的图形是star。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "A", "confidence": 0.85, "reason": "第三个出现的图形是square。"}`

### 4. `eval_multiple_choice_0015` · 多选问答 · `first_color`

- 指令: 视频中第一个出现的图形是什么颜色？ A. green B. yellow C. blue D. red
- 标准答案: `{"task": "multiple_choice", "answer": "B", "confidence": 0.86, "reason": "第一个出现的图形颜色是yellow。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "A", "confidence": 0.85, "reason": "第一个出现的图形颜色是green。"}`

### 5. `eval_multiple_choice_0016` · 多选问答 · `last_shape`

- 指令: 视频中最后出现的图形是什么形状？ A. star B. triangle C. square D. circle
- 标准答案: `{"task": "multiple_choice", "answer": "C", "confidence": 0.94, "reason": "最后一个出现的图形是square。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "D", "confidence": 0.86, "reason": "最后一个出现的图形是circle。"}`

### 6. `eval_multiple_choice_0018` · 多选问答 · `second_color`

- 指令: 视频中第二个出现的图形是什么颜色？ A. blue B. green C. yellow D. red
- 标准答案: `{"task": "multiple_choice", "answer": "B", "confidence": 0.84, "reason": "第二个出现的图形颜色是green。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "C", "confidence": 0.85, "reason": "第二个出现的图形颜色是yellow。"}`

### 7. `eval_multiple_choice_0019` · 多选问答 · `third_shape`

- 指令: 视频中第三个出现的图形是什么形状？ A. square B. triangle C. star D. circle
- 标准答案: `{"task": "multiple_choice", "answer": "D", "confidence": 0.96, "reason": "第三个出现的图形是circle。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "B", "confidence": 0.85, "reason": "第三个出现的图形是triangle。"}`

### 8. `eval_multiple_choice_0020` · 多选问答 · `third_shape`

- 指令: 视频中第三个出现的图形是什么形状？ A. star B. square C. circle D. triangle
- 标准答案: `{"task": "multiple_choice", "answer": "D", "confidence": 0.84, "reason": "第三个出现的图形是triangle。"}`
- 模型输出: `{"task": "multiple_choice", "answer": "B", "confidence": 0.86, "reason": "第三个出现的图形是square。"}`
