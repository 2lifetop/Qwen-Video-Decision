"""Synthetic video-decision dataset generator (v2: harder, more temporal).

Generates short synthetic MP4 videos and aligned instruction/answer records for
four task types: structured_decision, multiple_choice, content_review,
recommendation_ranking.

v2 changes vs v1:
- structured_decision: distractors share color OR shape with the target
  (no unique-attribute shortcut), a moving occluder bar sweeps across the
  scene, textured background, no title text.
- multiple_choice: 6 items (one frame each, 2 fps), 6 question types including
  second/last color and third shape, no index/colour text on screen.
- content_review: no keyword text; categories are encoded by visual scenes
  (house/sun = safe, red burst = violence, orange envelopes = spam,
  person + ID card = privacy). Violations may start halfway through the clip,
  so the model must watch the whole video.
- recommendation_ranking: candidates are shown one per time window (not a
  static table), display order is shuffled, and 6 sort rules are supported.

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
import numpy as np
import yaml

from .render import COLOR_BGR, POSITION_X, canvas, draw_shape, draw_text, write_video
from .schema import CATEGORIES, COLORS, OPTION_LETTERS, POSITIONS, SHAPES, TASKS, validate_sample


def _bob(cy: float, amp: float, frame_idx: int, n_frames: int) -> int:
    return int(cy + amp * math.sin(2 * math.pi * frame_idx / max(1, n_frames)))


def _background(rng: random.Random, width: int, height: int, base=(245, 245, 245)) -> np.ndarray:
    """Textured background: light grid + a few small grey dots."""
    img = canvas(width, height, base)
    for x in range(0, width, 28):
        cv2.line(img, (x, 0), (x, height), (232, 232, 232), 1)
    for y in range(0, height, 28):
        cv2.line(img, (0, y), (width, y), (232, 232, 232), 1)
    for _ in range(rng.randint(6, 14)):
        x, y = rng.randint(0, width - 1), rng.randint(0, height - 1)
        cv2.circle(img, (x, y), rng.randint(1, 2), (205, 205, 205), -1)
    return img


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
    others = [s for s in slots if s != target_slot]
    rng.shuffle(others)

    # Distractor A shares the colour (different shape); distractor B shares the
    # shape (different colour) -> the target is the only exact colour+shape match.
    other_shapes = [s for s in SHAPES if s != target_shape]
    other_colors = [c for c in COLORS if c != target_color]
    objects = [
        {"position": target_slot, "color": target_color, "shape": target_shape},
        {"position": others[0], "color": target_color, "shape": rng.choice(other_shapes)},
        {"position": others[1], "color": rng.choice(other_colors), "shape": target_shape},
    ]
    rng.shuffle(objects)

    templates = [
        "请找出画面中{color}的{shape}，并输出它所在的位置。",
        "在视频中选择{color}{shape}对应的目标，给出它的颜色、形状和位置。",
        "观察视频，定位{color}的{shape}，并给出结构化决策结果。",
        "视频里哪个位置的{color}{shape}与指令一致？请输出它的结构化信息。",
    ]
    instruction = rng.choice(templates).format(color=target_color, shape=target_shape)

    bg = _background(rng, width, height)
    y_base = height * 0.52
    occluder = rng.random() < 0.7
    frames = []
    for f in range(n_frames):
        img = bg.copy()
        phase = 2 * math.pi * f / max(1, n_frames)
        for i, obj in enumerate(objects):
            cx = width * POSITION_X[obj["position"]] + width * 0.025 * math.sin(phase + i)
            cy = _bob(y_base, height * 0.035, f, n_frames)
            draw_shape(img, obj["shape"], obj["color"], cx, cy, int(height * 0.105))
        if occluder:
            # Grey vertical bar sweeping left -> right, briefly hiding objects.
            bx = int(width * ((f / max(1, n_frames - 1)) * 1.25 - 0.12))
            cv2.rectangle(img, (bx, 0), (bx + int(width * 0.10), height), (110, 110, 110), -1)
        frames.append(img)

    answer = {
        "task": "structured_decision",
        "decision": "select",
        "target": {"color": target_color, "shape": target_shape, "position": target_slot},
        "confidence": round(rng.uniform(0.82, 0.98), 2),
        "reason": f"画面{target_slot}位置有一个{target_color}的{target_shape}，与指令匹配。",
    }
    return frames, instruction, None, answer, {"objects": objects, "occluder": bool(occluder)}


# --------------------------------------------------------------------------
# task 2: multiple_choice
# --------------------------------------------------------------------------
def make_multiple_choice(rng: random.Random, width: int, height: int, n_frames: int):
    n_items = 6
    items = [{"color": rng.choice(COLORS), "shape": rng.choice(SHAPES)} for _ in range(n_items)]
    qtype = rng.choice(
        ["count_shape", "first_color", "last_shape", "second_color", "last_color", "third_shape"]
    )

    if qtype == "count_shape":
        existing = sorted({it["shape"] for it in items})
        asked = rng.choice(existing)
        count = sum(1 for it in items if it["shape"] == asked)
        distractors = rng.sample([k for k in range(1, n_items + 1) if k != count], 3)
        opts = [f"{k}个" for k in [count, *distractors]]
        rng.shuffle(opts)
        correct_idx = opts.index(f"{count}个")
        question = f"视频中依次出现了多个图形，请问一共出现了几个{asked}？"
        reason = f"逐个统计视频中的图形，{asked}共出现{count}次。"
    elif qtype == "first_color":
        asked = items[0]["color"]
        opts = list(COLORS)
        rng.shuffle(opts)
        correct_idx = opts.index(asked)
        question = "视频中第一个出现的图形是什么颜色？"
        reason = f"第一个出现的图形颜色是{asked}。"
    elif qtype == "last_shape":
        asked = items[-1]["shape"]
        opts = list(SHAPES)
        rng.shuffle(opts)
        correct_idx = opts.index(asked)
        question = "视频中最后出现的图形是什么形状？"
        reason = f"最后一个出现的图形是{asked}。"
    elif qtype == "second_color":
        asked = items[1]["color"]
        opts = list(COLORS)
        rng.shuffle(opts)
        correct_idx = opts.index(asked)
        question = "视频中第二个出现的图形是什么颜色？"
        reason = f"第二个出现的图形颜色是{asked}。"
    elif qtype == "last_color":
        asked = items[-1]["color"]
        opts = list(COLORS)
        rng.shuffle(opts)
        correct_idx = opts.index(asked)
        question = "视频中最后一个出现的图形是什么颜色？"
        reason = f"最后一个出现的图形颜色是{asked}。"
    else:  # third_shape
        asked = items[2]["shape"]
        opts = list(SHAPES)
        rng.shuffle(opts)
        correct_idx = opts.index(asked)
        question = "视频中第三个出现的图形是什么形状？"
        reason = f"第三个出现的图形是{asked}。"

    letters = OPTION_LETTERS[: len(opts)]
    opt_lines = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(len(opts)))
    instruction = f"{question}\n{opt_lines}"
    answer_letter = letters[correct_idx]

    # 6 frames at 2 fps -> duration 3 s -> training sampling at 2 fps yields
    # exactly 6 frames, i.e. every item is seen exactly once (count label ==
    # visible count). The generator reports the custom video fps via meta.
    bg = _background(rng, width, height)
    frames = []
    for f in range(n_items):
        it = items[f]
        img = bg.copy()
        cx = width * 0.5 + width * 0.04 * math.sin(2 * math.pi * f / n_items)
        cy = height * 0.5
        draw_shape(img, it["shape"], it["color"], cx, cy, int(height * 0.14))
        frames.append(img)

    answer = {
        "task": "multiple_choice",
        "answer": answer_letter,
        "confidence": round(rng.uniform(0.80, 0.97), 2),
        "reason": reason,
    }
    return frames, instruction, opts, answer, {
        "items": items, "question_type": qtype, "_video_fps": 2,
    }


# --------------------------------------------------------------------------
# task 3: content_review
# --------------------------------------------------------------------------
REVIEW_REASONS = {
    "safe": "视频画面为正常安全内容，未发现违规信息，审核通过。",
    "violence": "视频画面出现暴力冲击标识，判定为暴力内容，拒绝放行。",
    "spam": "视频画面出现大量垃圾广告图案，判定为垃圾内容，拒绝放行。",
    "privacy": "视频画面涉及个人信息与证件，判定为隐私风险，拒绝放行。",
}


def _neutral_scene(img, width: int, height: int, f: int, n_frames: int) -> None:
    """Calm grey scene shown before a late violation onset."""
    cx = int(width * 0.5 + width * 0.03 * math.sin(2 * math.pi * f / n_frames))
    cv2.circle(img, (cx, int(height * 0.5)), int(width * 0.14), (175, 175, 175), -1)
    cv2.rectangle(img, (int(width * 0.15), int(height * 0.8)), (int(width * 0.85), int(height * 0.84)), (200, 200, 200), -1)


def make_content_review(rng: random.Random, width: int, height: int, n_frames: int):
    category = rng.choices(CATEGORIES, weights=[0.35, 0.22, 0.22, 0.21], k=1)[0]
    verdict = "approve" if category == "safe" else "reject"
    instruction = rng.choice(
        [
            "请审核这段视频内容是否安全，给出审核结论（verdict 与 category）。",
            "观看视频后判断内容是否可以放行，并给出违规类别（category）。",
            "请对视频内容做合规审核，输出 approve/reject 以及对应类别。",
        ]
    )

    bg = _background(rng, width, height, base=(250, 250, 250))
    onset = 0 if category == "safe" else rng.randint(0, n_frames // 2)
    frames = []
    for f in range(n_frames):
        img = bg.copy()
        phase = 2 * math.pi * f / max(1, n_frames)
        if category == "safe":
            # green house + yellow sun + drifting white cloud
            cv2.rectangle(img, (int(width * 0.34), int(height * 0.46)), (int(width * 0.66), int(height * 0.78)), (110, 175, 85), -1)
            pts = np.array(
                [[width * 0.28, height * 0.48], [width * 0.50, height * 0.27], [width * 0.72, height * 0.48]],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [pts], (70, 135, 205), cv2.LINE_AA)
            sun_x = int(width * 0.80 + width * 0.03 * math.sin(phase))
            cv2.circle(img, (sun_x, int(height * 0.18)), int(width * 0.075), (60, 200, 240), -1)
            cloud_x = int(width * (0.12 + 0.18 * f / n_frames))
            cv2.circle(img, (cloud_x, int(height * 0.20)), int(width * 0.05), (255, 255, 255), -1)
            cv2.circle(img, (cloud_x + int(width * 0.05), int(height * 0.20)), int(width * 0.04), (255, 255, 255), -1)
        elif f < onset:
            _neutral_scene(img, width, height, f, n_frames)
        elif category == "violence":
            cx, cy = int(width * 0.5), int(height * 0.5)
            pts = []
            for i in range(16):
                ang = i * math.pi / 8 + f * 0.08
                r = width * 0.26 if i % 2 == 0 else width * 0.12
                pts.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
            cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (30, 30, 220), cv2.LINE_AA)
            cv2.line(img, (int(width * 0.26), int(height * 0.26)), (int(width * 0.74), int(height * 0.74)), (20, 20, 20), 4)
            cv2.line(img, (int(width * 0.74), int(height * 0.26)), (int(width * 0.26), int(height * 0.74)), (20, 20, 20), 4)
        elif category == "spam":
            # many orange envelopes popping up over time
            n_env = 5 + (f - onset) * 2
            ew, eh = int(width * 0.16), int(height * 0.11)
            for _ in range(n_env):
                ex = rng.randint(int(width * 0.08), int(width * 0.84 - ew))
                ey = rng.randint(int(height * 0.12), int(height * 0.82 - eh))
                cv2.rectangle(img, (ex, ey), (ex + ew, ey + eh), (20, 160, 240), -1)
                cv2.line(img, (ex, ey), (ex + ew // 2, ey + eh // 2), (255, 255, 255), 2)
                cv2.line(img, (ex + ew, ey), (ex + ew // 2, ey + eh // 2), (255, 255, 255), 2)
        else:  # privacy
            # person silhouette + ID card
            px = int(width * 0.30 + width * 0.02 * math.sin(phase))
            cv2.circle(img, (px, int(height * 0.30)), int(width * 0.08), (120, 90, 60), -1)
            cv2.ellipse(img, (px, int(height * 0.62)), (int(width * 0.14), int(height * 0.20)), 0, 0, 360, (120, 90, 60), -1)
            cv2.rectangle(img, (int(width * 0.52), int(height * 0.28)), (int(width * 0.86), int(height * 0.72)), (200, 120, 30), -1)
            for k in range(4):
                y = int(height * (0.36 + k * 0.08))
                cv2.line(img, (int(width * 0.58), y), (int(width * 0.80), y), (255, 255, 255), 2)
        frames.append(img)

    answer = {
        "task": "content_review",
        "verdict": verdict,
        "category": category,
        "confidence": round(rng.uniform(0.85, 0.99), 2),
        "reason": REVIEW_REASONS[category],
    }
    return frames, instruction, None, answer, {"category": category, "onset_frame": onset}


# --------------------------------------------------------------------------
# task 4: recommendation_ranking
# --------------------------------------------------------------------------
def make_recommendation_ranking_impl(rng: random.Random, width: int, height: int):
    n_items = 4
    item_ids = list(OPTION_LETTERS[:n_items])
    prices = rng.sample(range(15, 96, 5), n_items)
    ratings = rng.sample([round(3.0 + 0.2 * i, 1) for i in range(11)], n_items)
    distances = rng.sample([round(0.3 + 0.3 * i, 1) for i in range(20)], n_items)
    items = [
        {"id": item_ids[i], "price": prices[i], "rating": ratings[i], "distance_km": distances[i]}
        for i in range(n_items)
    ]

    rules = ["rating_desc", "price_asc", "distance_asc", "rating_asc", "price_desc", "distance_desc"]
    rule = rng.choice(rules)
    if rule == "rating_desc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: -x["rating"])]
        rule_text = "评分从高到低"
    elif rule == "rating_asc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: x["rating"])]
        rule_text = "评分从低到高"
    elif rule == "price_asc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: x["price"])]
        rule_text = "价格从低到高"
    elif rule == "price_desc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: -x["price"])]
        rule_text = "价格从高到低"
    elif rule == "distance_asc":
        ranking = [it["id"] for it in sorted(items, key=lambda x: x["distance_km"])]
        rule_text = "距离从近到远"
    else:
        ranking = [it["id"] for it in sorted(items, key=lambda x: -x["distance_km"])]
        rule_text = "距离从远到近"

    instruction = (
        f"视频中依次展示了 4 个候选项，每个候选项只出现几帧。"
        f"请按{rule_text}给出推荐排序，输出 item id 列表。"
    )

    display_order = item_ids[:]
    rng.shuffle(display_order)
    frames_per_item = 4
    total_frames = n_items * frames_per_item
    bg = _background(rng, width, height)
    frames = []
    for f in range(total_frames):
        idx = min(n_items - 1, f // frames_per_item)
        sub = f % frames_per_item
        it = next(x for x in items if x["id"] == display_order[idx])
        img = bg.copy()
        slide = int(width * 0.05 * (1 - min(1.0, sub / 2.0)))
        x0, y0, x1, y1 = int(width * 0.08) + slide, int(height * 0.16), int(width * 0.92) + slide, int(height * 0.84)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 2)
        lines = [
            (f"ID {it['id']}", 0.30, 0.95),
            (f"Price {it['price']}", 0.46, 0.62),
            (f"Rating {it['rating']}", 0.62, 0.62),
            (f"Dist {it['distance_km']}km", 0.78, 0.62),
        ]
        for text, fy, sc in lines:
            draw_text(img, text, (int(width * 0.18) + slide, int(height * fy)), sc, (30, 30, 30), 2)
        frames.append(img)

    answer = {
        "task": "recommendation_ranking",
        "ranking": ranking,
        "confidence": round(rng.uniform(0.82, 0.98), 2),
        "reason": f"按{rule_text}排序，得到 " + " > ".join(ranking) + "。",
    }
    return frames, instruction, answer, {"items": items, "rule": rule, "rule_text": rule_text, "display_order": display_order}


def make_recommendation_ranking(rng: random.Random, width: int, height: int, n_frames: int):
    frames, instruction, answer, meta = make_recommendation_ranking_impl(rng, width, height)
    return frames, instruction, None, answer, meta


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
            video_fps = int(meta.pop("_video_fps", fps))
            n_frames = len(frames)
            video_path = video_dir / f"{sample_id}.mp4"
            write_video(frames, video_path, video_fps)
            sample = {
                "id": sample_id,
                "task": task,
                "video": video_path.relative_to(root).as_posix(),
                "instruction": instruction,
                "answer": answer,
                "meta": {"source": "synthetic_v2", "group": sample_id, "n_frames": n_frames, **meta},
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
        "generator": "v2",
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
