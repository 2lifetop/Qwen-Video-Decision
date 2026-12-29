# 数据卡：Qwen4-Video-Decision 合成视频决策数据集（v1）

> 本数据卡描述 `configs/data.yaml` + `src/qwen_video_decision/generate_data.py` 生成的**合成**视频决策数据集。所有样本均由程序随机生成，不包含真实用户数据或第三方素材。

## 1. 数据集用途

- **训练**：作为 Qwen 系列视频-语言模型（默认基座 `Qwen/Qwen2.5-VL-3B-Instruct`）的 LoRA SFT 数据，训练模型"看视频 → 按指令输出结构化决策 JSON"的能力。
- **冒烟验证**：验证原生视频输入链路（mp4 解码 → processor 抽帧 → 多模态 token → 生成 JSON）是否打通。
- **能力覆盖**：四类视频决策任务——结构化决策、多选问答、内容审核判定、推荐排序。

## 2. 数据集规模与划分

| 项目 | 默认值 | 说明 |
|---|---|---|
| 每任务样本数 | 100（`per_task`） | 可在 `configs/data.yaml` 中调整 |
| 任务数 | 4（`tasks`） | 见下文四类任务 |
| 总样本数 | **400** | `4 × per_task`；每个样本对应一个独立 mp4 |
| 随机种子 | 42（`seed`） | 同种子同配置可复现 |
| 划分比例 | 8 / 1 / 1（`split`） | **按任务分层**抽样，每个任务约 80 train / 10 val / 10 test |
| 划分随机源 | `seed + 7` | 由 `validate_data.py` 固定，结果可复现 |

划分在 `src/qwen_video_decision/validate_data.py` 中完成：对每个任务分别打乱、按比例切分，再合并写入 `data/splits/{train,val,test}.jsonl`。实际数量以 `reports/data_report.md` 为准（`per_task` 较小时按 `max(1, round(n*ratio))` 保证 val/test 非空，因此小样本下比例会偏离 8/1/1）。

## 3. 四类任务的生成逻辑与标签定义

所有任务的随机数生成器按 `seed * 100003 + task_index * 10007 + sample_index` 独立播种，样本 ID 形如 `<task>_<四位序号>`。答案字段定义以 `prompts/decision_schema.json` 与 `schema.py::validate_answer` 为准。

### 3.1 结构化决策 `structured_decision`

- **画面**：从 `left / center / right` 三个位置中随机取 3 个，各放一个带轻微上下摆动（正弦，幅度约 3.5% 画面高）的图形；图形由 4 种颜色（`red/green/blue/yellow`）× 4 种形状（`circle/square/triangle/star`）随机组合，顶部固定文字 `SELECT TARGET`。
- **指令**：三种中文模板随机选一，模板中显式写出目标颜色与形状，要求定位并给出颜色、形状、位置。
- **标签**：
  - `decision = "select"`
  - `target = {"color", "shape", "position"}`，取自 `COLORS × SHAPES × POSITIONS`
  - `confidence ∈ [0.82, 0.98]`（随机），`reason` 为固定中文模板（"画面{position}位置有一个{color}的{shape}，与指令匹配。"）
- **meta**：`objects` 记录三个对象的 `position/color/shape`，`group = sample_id`。

### 3.2 多选问答 `multiple_choice`

- **画面**：4 个图形依次出现，每个图形恰好占 1 帧（整段视频共 4 帧，居中、轻微摆动），顶部显示序号 `1/4`…`4/4`；不再绘制颜色英文，避免直接读文字取巧。4 帧保证 `qwen_vl_utils` 采样时每个图形恰好出现一次，计数标签与画面可见计数严格一致。
- **题型**（`question_type`，三选一）：
  - `count_shape`：统计某形状出现次数，选项为 `1个/2个/3个/4个`；
  - `last_shape`：最后出现的图形形状，选项为四种形状英文；
  - `first_color`：第一个出现的图形颜色，选项为四种颜色英文。
- **指令**：问题 + 4 个打乱顺序的选项 `A. …` 至 `D. …`。
- **标签**：`answer ∈ {"A","B","C","D"}`（正确选项字母），`confidence ∈ [0.80, 0.97]`，`reason` 为对应中文解释模板；样本顶层另存 `options`（打乱后的选项文本列表）。
- **meta**：`items`（4 个 `color/shape`）、`question_type`。

### 3.3 内容审核判定 `content_review`

- **画面**：全屏固定版式——顶部 `CONTENT REVIEW`，中央为图标（`safe` 为绿色对勾圆环，其余为红色/橙色叉号），底部为类别关键词（`SAFE / VIOLENCE / SPAM / PRIVACY`）与随帧增长的进度条；背景为浅灰纯色。
- **类别分布**：`safe 0.40 / violence 0.20 / spam 0.20 / privacy 0.20`（`random.choices` 加权采样，非严格均衡）。
- **指令**：三种中文审核模板随机选一。
- **标签**：`verdict = "approve"`（仅 `safe`）或 `"reject"`（其余三类），`category ∈ {safe, violence, spam, privacy}`，`confidence ∈ [0.85, 0.99]`，`reason` 为按类别固定的中文理由。
- **meta**：`keyword`。

### 3.4 推荐排序 `recommendation_ranking`

- **画面**：4 个候选项（ID 为 `A/B/C/D`）逐行展示，每行文本形如 `A: $35 | 4.2star | 0.9km`，并有随帧移动的高亮行（`CANDIDATES` 标题）。
- **属性**：价格从 `15–95`（步长 5）中无放回抽 4 个；评分为 `3.0–5.0`（步长 0.2）抽 4 个；距离为 `0.3–6.0`（步长 0.3）抽 4 个；均保证 4 个值互不相同。
- **排序规则**（`rule`，三选一）：`rating_desc`（评分从高到低）、`price_asc`（价格从低到高）、`distance_asc`（距离从近到远）；指令中写明规则，要求输出 item id 列表。
- **标签**：`ranking = [id, ...]`（4 个唯一 ID 按规则排序），`confidence ∈ [0.82, 0.98]`，`reason` 为 "按{规则}排序，得到 X > Y > Z > W。"。
- **meta**：`items`（`id/price/rating/distance_km`）、`rule`、`rule_text`。

### 3.5 样本通用结构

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

`validate_sample` 会校验必需字段（`id/task/video/instruction/answer`）、`video` 为相对 `.mp4` 路径（拒绝绝对路径与 `..`）、`answer.task == task` 以及各任务专属约束（如 `approve` 必须配 `safe`、`reject` 不能配 `safe`；`ranking` 为 3–4 个互不重复的候选 ID `A/B/C/D`）。

## 4. 合成视频规格

| 属性 | 取值 | 来源 |
|---|---|---|
| 分辨率 | 224 × 224 | `configs/data.yaml` → `video.width/height` |
| 帧率 | 4 fps | `video.fps` |
| 帧数 | 12–16 帧（逐样本随机；多选问答固定 4 帧） | `video.min_frames / max_frames` |
| 时长 | 约 3.0–4.0 秒 | 帧数 ÷ 帧率 |
| 编码 | `mp4v`（MPEG-4 Part 2） | `video.codec`；`render.write_video` |
| 渲染方式 | OpenCV 绘图原语（圆/方/三角/五角星、文字、矩形）画在纯色浅灰画布上 | `render.py` |
| 每样本文件 | `data/videos/<id>.mp4`，一视频一样本 | `generate_data.py` |

**关于运动**：三类非审核任务通过正弦上下摆动或逐项切换/高亮行让画面"确实在动"，但不存在真实相机运动、遮挡、光照变化或复杂场景。

## 5. 已知局限

1. **合成画面过于简单**：纯色背景 + 几何图形/文字，无纹理、无光照变化、无遮挡、无真实物体与人物，与真实视频的视觉复杂度差距极大。
2. **颜色、形状、文本标签显式可见**：答案所需的全部信息都以大号字体或高饱和色块直接画在画面上（如审核任务的 `VIOLENCE` 关键词、排序任务的 `$35 | 4.2star | 0.9km` 文本）。模型无需真正"理解视频内容"，只需 OCR / 颜色识别即可答对。
3. **存在明显的捷径学习（shortcut learning）风险**：例如审核任务中颜色与关键词、图标与类别强绑定；排序任务中"距离"数值直接以文本给出；结构化决策中目标颜色/形状在指令中已显式给出、只需定位。模型可能学到"读屏幕文字"而非"看视频做决策"，在真实视频上泛化会显著退化。
4. **与真实业务分布差距大**：缺少真实的内容审核语义（如暴力/垃圾/隐私的真实表现）、真实商品信息、真实用户指令分布与噪声；任务指令模板固定（每任务仅 3 种），语言多样性低。
5. **标签为规则生成**：`confidence` 为随机均匀采样而非模型真实置信度，`reason` 为固定模板，不是人类标注的推理过程；若直接用于训练"理由"或"置信度"，模型学到的只是模板复现。
6. **类别分布不均衡**：审核任务 `safe` 占 40%，其余各 20%，直接训练会使模型偏向 `approve`；多选各题型、排序各规则为均匀随机，但具体选项分布受随机抽样影响。
7. **规模小、划分方差大**：默认 400 条，每任务仅 100 条（val/test 各约 10 条），指标置信区间宽；小 `per_task` 时 val/test 被强制至少 1 条，比例偏离 8/1/1。
8. **无难度分层与负样本设计**：不存在"易混淆"样本（如两个同色不同形状、仅差 0.1 的评分）、对抗样本或指令歧义样本；也不存在"视频中不存在目标"的情况（结构化决策保证目标存在）。
9. **视频编码兼容性**：`mp4v` 为较老编码，部分浏览器/播放器或非 OpenCV 解码链路可能不兼容，必要时转码为 H.264。

## 6. 偏差与风险

| 风险 | 说明 | 缓解建议 |
|---|---|---|
| 视觉捷径 | 答案信息以文字/颜色直接暴露 | 真实数据接入后与合成数据混合；评测时增加真实视频与扰动版本（去文字、换色）对比 |
| 分布偏差 | 合成数据只覆盖 4 类简单任务 | 仅作链路验证/预热，不作为最终能力评估依据 |
| 类别不平衡 | 审核 `safe` 40%，其余 20% | 重采样/加权损失；或按业务先验重设 `weights` |
| 模板化答案 | `reason`/`confidence` 固定或随机 | 训练时可将 `reason` 降权或替换为人工/教师标注；评测只关注结构化字段 |
| 过拟合风险 | 数据量小、模板少 | 正则化（LoRA 低秩、dropout）、早停、在真实 holdout 上评估 |
| 隐私与合规 | 合成数据本身无隐私问题；但后续真实视频可能含人脸/隐私信息 | 真实视频需脱敏、授权、审核后再入库（见第 7、8 节） |

## 7. 许可与使用建议

- **代码许可**：本仓库当前**未包含 LICENSE 文件**，默认保留所有权利；在未明确许可前，不应将代码或数据用于对外分发或商业用途。
- **数据许可**：合成视频与标注由本仓库脚本生成，可随仓库一并按项目最终确定的许可发布；不涉及第三方素材版权。
- **模型许可**：基座 `Qwen/Qwen2.5-VL-3B-Instruct` 遵循其自身模型许可（以 Hugging Face 模型卡为准）；商用或再分发前请核对对应许可条款。
- **使用建议**：
  1. 将本数据集定位为**教学/链路验证/回归冒烟**用途，不要据此宣称真实业务性能。
  2. 训练与评测时**分别**报告合成 test 集与真实 holdout 集指标，避免只看合成集高分。
  3. 评测结构化字段准确率时，同时统计"去掉画面文字后的准确率"，以量化捷径学习程度。
  4. 真实视频接入前，确认采集/使用授权、完成人脸与个人信息脱敏，并保留来源与许可记录。

## 8. 扩展方向

1. **真实视频 + 教师模型标注**：引入业务真实视频，用更强的教师模型（如本地 Qwen3.8-27B / Qwen2.5-VL-7B，经 llama.cpp/Ollama/vLLM 的 OpenAI 兼容接口或本地 transformers）对抽帧视频做标注，再经 `schema.validate_answer` 校验、抽样人工复核后入库。仓库已提供脚手架 `src/qwen_video_decision/teacher_label.py`（支持 `openai_compatible` 与 `local_transformers` 两种后端，输出失败会记录 `error` 并重试一次）。
2. **数据混合与配比**：合成数据（保底、可控、可复现）+ 真实教师标注数据（分布真实）按比例混合，逐步提高真实数据占比。
3. **更贴近业务的审核类别与排序规则**：扩展 `schema.py` 的 `CATEGORIES` / 排序 `rule` 与生成逻辑，覆盖真实违规类型与业务排序目标（如转化率、多样性）。
4. **更难的合成变体**：加入干扰项（同色不同形、近似属性）、遮挡、多目标、无目标（拒答）样本、随机字体/位置/噪声，降低捷径可学性。
5. **评测与错误分析**：在 `test.jsonl` 与真实 holdout 上计算结构化字段准确率、选择题准确率、排序 NDCG / 完全匹配率，并按任务、难度、是否依赖文字线索分桶分析错误。
6. **标注质量与人工复核**：为教师标注加入置信度阈值、多人一致性（如 2 人复核）、争议样本仲裁与抽检比例，形成可追溯的标注版本。
