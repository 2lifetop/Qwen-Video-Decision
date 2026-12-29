"""Synthetic video-decision dataset generator.

Generates short synthetic MP4 videos and aligned instruction/answer records for
four task types: structured_decision, multiple_choice, content_review,
recommendation_ranking.

Usage:
    python -m qwen_video_decision.generate_data --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import yaml

from .render import POSITION_X, SHAPE_LIST, canvas, draw_shape, draw_text, write_video
from .schema import CATEGORIES, COLORS, OPTION_LETTERS, POSITIONS, SHAPES, TASKS, validate_sample


def _bob(cy: float, amp: float, frame_idx: int, n_frames: int) -> int:
    """Gentle vertical oscillation so every clip is a real moving video."""
    return int(cy + amp * math.sin(2 * math.pi * frame_idx / max(1, n_frames)))


# --------------------------------------------------------------------------
# task 1: structured_decision
# --------------------------------------------------------------------------
def make_structured_decision(rng: random.Random, width: int, height: int, n_frames: int):
    positions = list(POSITIONS)
    rng.shuffle(positions)
    slots = positions[:3]
    target_slot = rng.choice(slots)
    target_color = rng.choice(COLORS)
    target_shape = rng.choice(SHAPES)

    objects = []
    for slot in slots:
        if slot == target_slot:
            objects.append({"position": slot, "color": target_color, "shape": target_shape})
        else:
            while True:
                c, s = rng.choice(COLORS), rng.choice(SHAPES)
                if (c, s) != (target_color, target_shape):
                    break
            objects.append({"position": slot, "color": c, "shape": s})

    templates = [
        "请找出画面中{color}的{shape}，并输出它所在的位置。",
        "在视频中选择{color}{shape}对应的目标，给出它的颜色、形状和位置。",
        "观察视频，定位{color}的{shape}，并给出结构化决策结果。",
    ]
    instruction = rng.choice(templates).format(color=target_color, shape=target_shape)

    y_base = height * 0.52
    frames = []
    for f in range(n_frames):
        img = canvas(width, height)
        for obj in objects:
            cx = width * POSITION_X[obj["position"]]
            cy = _bob(y_base, height * 0.035, f, n_frames)
            draw_shape(img, obj["shape"], obj["color"], cx, cy, int(height * 0.11))
        draw_text(img, "SELECT TARGET", (width // 2, int(height * 0.12)), 0.55, center=True)
        frames.append(img)

    answer = {
        "task": "structured_decision",
        "decision": "select",
        "target": {"color": target_color, "shape": target_shape, "position": target_slot},
        "confidence": round(rng.uniform(0.82, 0.98), 2),
        "reason": f"画面{target_slot}位置有一个{target_color}的{target_shape}，与指令匹配。",
    }
    return frames, instruction, None, answer, {"objects": objects}


# --------------------------------------------------------------------------
# task 2: multiple_choice
# --------------------------------------------------------------------------
def make_multiple_choice(rng: random.Random, width: int, height: int, n_frames: int):
    n_items = 4
    items = [{"color": rng.choice(COLORS), "shape": rng.choice(SHAPES)} for _ in range(n_items)]
    qtype = rng.choice(["count_shape", "last_shape", "first_color"])

    if qtype == "count_shape":
        existing = sorted({it["shape"] for it in items})
        asked = rng.choice(existing)
        count = sum(1 for it in items if it["shape"] == asked)
        opts = [f"{k}个" for k in (1, 2, 3, 4)]
        rng.shuffle(opts)
        correct_idx = opts.index(f"{count}个")
        question = f"视频中依次出现了多个图形，请问一共出现了几个{asked}？"
        reason = f"逐个统计视频中的图形，{asked}共出现{count}次。"
    elif qtype == "last_shape":
        asked_shape = items[-1]["shape"]
        opts = list(SHAPES)
        rng.shuffle(opts)
        correct_idx = opts.index(asked_shape)
        question = "视频中最后出现的图形是什么形状？"
        reason = f"最后一个出现的图形是{asked_shape}。"
    else:
        asked_color = items[0]["color"]
        opts = list(COLORS)
        rng.shuffle(opts)
        correct_idx = opts.index(asked_color)
        question = "视频中第一个出现的图形是什么颜色？"
        reason = f"第一个出现的图形颜色是{asked_color}。"

    letters = OPTION_LETTERS[: len(opts)]
    opt_lines = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
    instruction = f"{question}\n{opt_lines}"
    answer_letter = letters[correct_idx]

    # One frame per item: qwen_vl_utils always samples at least 4 frames for
    # a >=4-frame video, so every item appears exactly once in the model input.
    # This keeps the count_shape label equal to the visible object count.
    per_item = 1
    y_base = height * 0.52
    frames = []
    for f in range(n_items):
        idx = f
        it = items[idx]
        img = canvas(width, height)
        cy = _bob(y_base, height * 0.03, f, n_items)
        draw_shape(img, it["shape"], it["color"], width * 0.5, cy, int(height * 0.15))
        draw_text(img, f"{idx + 1}/{n_items}", (width // 2, int(height * 0.13)), 0.7, center=True)
        frames.append(img)

    answer = {
        "task": "multiple_choice",
        "answer": answer_letter,
        "confidence": round(rng.uniform(0.80, 0.97), 2),
        "reason": reason,
    }
    return frames, instruction, opts, answer, {"items": items, "question_type": qtype}


# --------------------------------------------------------------------------
# task 3: content_review
# --------------------------------------------------------------------------
REVIEW_KEYWORDS = {
    "safe": ("SAFE", (70, 170, 70)),
    "violence": ("VIOLENCE", (30, 30, 220)),
    "spam": ("SPAM", (20, 160, 220)),
    "privacy": ("PRIVACY", (200, 120, 30)),
}
REVIEW_REASONS = {
    "safe": "视频画面为正常安全内容，未发现违规信息，审核通过。",
    "violence": "视频画面出现暴力相关标识，判定为暴力内容，拒绝放行。",
    "spam": "视频画面出现垃圾营销/垃圾信息标识，判定为垃圾内容，拒绝放行。",
    "privacy": "视频画面涉及隐私泄露标识，判定为隐私风险，拒绝放行。",
}


def make_content_review(rng: random.Random, width: int, height: int, n_frames: int):
    category = rng.choices(CATEGORIES, weights=[0.40, 0.20, 0.20, 0.20], k=1)[0]
    verdict = "approve" if category == "safe" else "reject"
    keyword, accent = REVIEW_KEYWORDS[category]
    instruction = rng.choice(
        [
            "请审核这段视频内容是否安全，给出审核结论（verdict 与 category）。",
            "观看视频后判断内容是否可以放行，并给出违规类别（category）。",
            "请对视频内容做合规审核，输出 approve/reject 以及对应类别。",
        ]
    )

    frames = []
    for f in range(n_frames):
        img = canvas(width, height)
        bar_w = int(width * (0.25 + 0.65 * (f + 1) / n_frames))
        cv2.rectangle(img, (0, height - 26), (bar_w, height), accent, -1)
        cx, cy = int(width * 0.5), int(height * 0.33)
        if category == "safe":
            cv2.circle(img, (cx, cy), 34, accent, 5, cv2.LINE_AA)
            cv2.line(img, (cx - 16, cy + 2), (cx - 4, cy + 15), accent, 6, cv2.LINE_AA)
            cv2.line(img, (cx - 4, cy + 15), (cx + 20, cy - 14), accent, 6, cv2.LINE_AA)
        else:
            cv2.line(img, (cx - 30, cy - 30), (cx + 30, cy + 30), accent, 9, cv2.LINE_AA)
            cv2.line(img, (cx - 30, cy + 30), (cx + 30, cy - 30), accent, 9, cv2.LINE_AA)
        draw_text(img, keyword, (width // 2, int(height * 0.66)), 0.85, color=accent, thickness=3, center=True)
        draw_text(img, "CONTENT REVIEW", (width // 2, int(height * 0.13)), 0.5, center=True)
        frames.append(img)

    answer = {
        "task": "content_review",
        "verdict": verdict,
        "category": category,
        "confidence": round(rng.uniform(0.85, 0.99), 2),
        "reason": REVIEW_REASONS[category],
    }
    return frames, instruction, None, answer, {"keyword": keyword}


# --------------------------------------------------------------------------
# task 4: recommendation_ranking
# --------------------------------------------------------------------------
def make_recommendation_ranking(rng: random.Random, width: int, height: int, n_frames: int):
    n_items = 4
    item_ids = list(OPTION_LETTERS[:n_items])
    prices = rng.sample(range(15, 96, 5), n_items)
    ratings = rng.sample([round(3.0 + 0.2 * i, 1) for i in range(11)], n_items)
    distances = rng.sample([round(0.3 + 0.3 * i, 1) for i in range(20)], n_items)
    items = [
        {"id": item_ids[i], "price": prices[i], "rating": ratings[i], "distance_km": distances[i]}
        for i in range(n_items)
    ]

    rule = rng.choice(["rating_desc", "price_asc", "distance_asc"])
    if rule == "rating_desc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: -x["rating"])]
        rule_text = "评分从高到低"
        instruction = "视频中展示了 4 个候选项及其评分。请按评分从高到低给出推荐排序，输出 item id 列表。"
    elif rule == "price_asc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: x["price"])]
        rule_text = "价格从低到高"
        instruction = "视频中展示了 4 个候选项及其价格。请按价格从低到高给出推荐排序，输出 item id 列表。"
    else:
        ranking = [it["id"] for it in sorted(items, key=lambda x: x["distance_km"])]
        rule_text = "距离从近到远"
        instruction = "视频中展示了 4 个候选项及其距离。请按距离从近到远给出推荐排序，输出 item id 列表。"

    frames = []
    row_y = [int(height * 0.30), int(height * 0.45), int(height * 0.60), int(height * 0.75)]
    for f in range(n_frames):
        img = canvas(width, height)
        draw_text(img, "CANDIDATES", (width // 2, int(height * 0.12)), 0.6, center=True)
        scan = int((f / max(1, n_frames)) * n_items)
        for i, it in enumerate(items):
            line = f"{it['id']}: ${it['price']} | {it['rating']}star | {it['distance_km']}km"
            color = (200, 60, 30) if i == scan else (30, 30, 30)
            draw_text(img, line, (width // 2, row_y[i]), 0.62, color=color, center=True)
        frames.append(img)

    answer = {
        "task": "recommendation_ranking",
        "ranking": ranking,
        "confidence": round(rng.uniform(0.82, 0.98), 2),
        "reason": f"按{rule_text}排序，得到 " + " > ".join(ranking) + "。",
    }
    return frames, instruction, None, answer, {"items": items, "rule": rule, "rule_text": rule_text}


GENERATORS = {
    "structured_decision": make_structured_decision,
    "multiple_choice": make_multiple_choice,
    "content_review": make_content_review,
    "recommendation_ranking": make_recommendation_ranking,
}


def generate(config_path: str | Path, project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    vcfg = cfg["video"]
    width, height, fps = int(vcfg["width"]), int(vcfg["height"]), int(vcfg["fps"])
    min_frames, max_frames = int(vcfg["min_frames"]), int(vcfg["max_frames"])
    per_task = int(cfg["per_task"])
    id_prefix = str(cfg.get("id_prefix", ""))
    tasks = list(cfg.get("tasks", TASKS))
    paths = cfg["paths"]
    video_dir = root / paths["videos"]
    gen_dir = root / paths["generated"]
    video_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    all_samples: list[dict[str, Any]] = []
    invalid = 0
    for task in tasks:
        gen = GENERATORS[task]
        task_samples = []
        for i in range(per_task):
            rng = random.Random(seed * 100003 + TASKS.index(task) * 10007 + i)
            sample_id = f"{id_prefix}{task}_{i:04d}"
            n_frames = rng.randint(min_frames, max_frames)
            frames, instruction, options, answer, meta = gen(rng, width, height, n_frames)
            n_frames = len(frames)
            video_path = video_dir / f"{sample_id}.mp4"
            write_video(frames, video_path, fps)
            sample = {
                "id": sample_id,
                "task": task,
                "video": video_path.relative_to(root).as_posix(),
                "instruction": instruction,
                "answer": answer,
                "meta": {"source": "synthetic", "group": sample_id, "n_frames": n_frames, **meta},
            }
            if options is not None:
                sample["options"] = options
            errs = validate_sample(sample)
            if errs:
                invalid += 1
                print(f"[INVALID] {sample_id}: {errs}")
            task_samples.append(sample)
        out_path = gen_dir / f"{task}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for s in task_samples:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        all_samples.extend(task_samples)
        print(f"generated {len(task_samples)} samples -> {out_path.relative_to(root)}")

    summary = {
        "seed": seed,
        "per_task": per_task,
        "tasks": tasks,
        "total": len(all_samples),
        "invalid": invalid,
        "video_dir": paths["videos"],
        "generated_dir": paths["generated"],
    }
    (gen_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic video-decision dataset")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    summary = generate(args.config, args.root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
