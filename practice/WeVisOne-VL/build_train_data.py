#!/usr/bin/env python
"""WeVisOne-VL 训练小用例：构建 SFT / RL 数据集。

数据来源（需先按 README「推理」一节跑过 CLI 推理）：

    data/dog.jpg                              # 训练图片
    result/wevisone/detection/result.json     # 检测输出（dog/car/bicycle/motorcycle 框）
    result/wevisone/matting/result.json       # 抠图输出（dog 的框 + <OBJ>）
    result/wevisone/matting/masks/mask_000.png  # dog 的 alpha matte（0-255 灰度 PNG）

产物写入 WeVisOne-VL 仓库的 outputs/wevisone_small/（已被其 .gitignore 忽略）：

    images/dog.jpg, masks/dog_matte.png   # 自包含副本，JSONL 引用绝对路径
    sft_data.jsonl + sft_data.yaml        # SFT 数据（含 mask 样本，训练像素解码器）
    rl_prompts.jsonl                      # RL (GRPO) 提示，带 task 字段选奖励函数

用法（在 start-deep-learning/ 下）：

    python practice/WeVisOne-VL/build_train_data.py --repo <WeVisOne-VL 路径>

    # 或先指定环境变量，之后省去 --repo
    export WEVISONE_REPO=<WeVisOne-VL 路径>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

# start-deep-learning 仓库根目录（本脚本位于 practice/WeVisOne-VL/ 下）
SDL_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    env_repo = os.environ.get("WEVISONE_REPO")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--repo",
        default=env_repo,
        required=env_repo is None,
        help="WeVisOne-VL 仓库路径（也可用环境变量 WEVISONE_REPO 指定）",
    )
    parser.add_argument(
        "--out",
        default="outputs/wevisone_small",
        help="仓库内的输出子目录（默认 outputs/wevisone_small）",
    )
    return parser.parse_args()


def make_row(user: str, assistant: str, images=None, masks=None, task=None) -> dict:
    row = {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }
    if images:
        row["images"] = images
    if masks:
        row["masks"] = masks
    if task:
        row["task"] = task
    return row


def main() -> None:
    args = parse_args()
    repo = Path(args.repo).expanduser()
    if not (repo / "wevisone_vl").is_dir():
        raise SystemExit(f"不是 WeVisOne-VL 仓库: {repo}（用 --repo 指定）")

    out = repo / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    # -- 依赖 README「推理」一节的输出
    image = SDL_ROOT / "data/dog.jpg"
    det_json = SDL_ROOT / "result/wevisone/detection/result.json"
    mat_json = SDL_ROOT / "result/wevisone/matting/result.json"
    mask_png = SDL_ROOT / "result/wevisone/matting/masks/mask_000.png"
    required = [
        (image, "data/dog.jpg"),
        (det_json, "result/wevisone/detection/（README「推理」检测命令输出）"),
        (mat_json, "result/wevisone/matting/（README「推理」抠图命令输出）"),
        (mask_png, "result/wevisone/matting/masks/mask_000.png"),
    ]
    for path, hint in required:
        if not path.is_file():
            raise SystemExit(f"缺少 {path}，请先运行 README「推理」一节生成 {hint}")

    det = json.loads(det_json.read_text(encoding="utf-8"))
    mat = json.loads(mat_json.read_text(encoding="utf-8"))

    # -- 自包含副本（官方 training/README.md 建议引用绝对路径）
    image_copy = out / "images/dog.jpg"
    mask_copy = out / "masks/dog_matte.png"
    shutil.copy2(image, image_copy)
    shutil.copy2(mask_png, mask_copy)

    # 从检测响应中截取 dog 片段，构造 referring 样本
    dog_segment = next(
        (segment.strip() for segment in det["response"].split(",") if "<ref>dog</ref>" in segment),
        None,
    )
    if dog_segment is None:
        raise SystemExit("检测输出中没有 dog 类别，请先按 README「推理」一节的检测命令生成")

    # -- SFT 样本：prompt 沿用官方模板（wevisone_vl/prompts.py 的 build_prompt 产物）
    sft_rows = [
        # 1. 像素级 matting：答案带 <OBJ>、masks 提供全图 alpha matte，训练像素解码器
        make_row(
            f"<image>\n{mat['prompt']}",
            mat["response"],
            images=[str(image_copy)],
            masks=[str(mask_copy)],
        ),
        # 2. 目标级开放词表检测：四类目标的框
        make_row(f"<image>\n{det['prompt']}", det["response"], images=[str(image_copy)]),
        # 3. 目标级 referring：单类表达
        make_row(
            "<image>\nLocate the instances that match the following description: dog.",
            dog_segment,
            images=[str(image_copy)],
        ),
        # 4. 拒识（可靠拒绝）：图中没有 cat，正确答案是 none
        make_row(
            "<image>\nLocate the instances that match the following description: cat.",
            "<ref>cat</ref><box>none</box>",
            images=[str(image_copy)],
        ),
        # 5. 纯文本样本：无 images/masks，只贡献语言损失
        make_row("Hello", "Hi."),
    ]
    (out / "sft_data.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sft_rows), encoding="utf-8"
    )

    # -- SFT 混合配置（path 相对本 YAML 所在目录）
    (out / "sft_data.yaml").write_text(
        "datasets:\n  - path: sft_data.jsonl\n    ratio: 1.0\n", encoding="utf-8"
    )

    # -- RL 提示：最后一条 assistant 消息成为参考答案（奖励的 ground truth），
    #    task 字段选择 training/rl/reward.py 的奖励函数
    rl_rows = [
        make_row(
            f"<image>\n{det['prompt']}",
            det["response"],
            images=[str(image_copy)],
            task="detection",
        ),
        make_row(
            "<image>\nLocate the instances that match the following description: dog.",
            dog_segment,
            images=[str(image_copy)],
            task="referring",
        ),
        make_row(
            "<image>\nLocate the instances that match the following description: cat.",
            "<ref>cat</ref><box>none</box>",
            images=[str(image_copy)],
            task="referring",
        ),
    ]
    (out / "rl_prompts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rl_rows), encoding="utf-8"
    )

    print(f"wrote {len(sft_rows)} SFT samples -> {out / 'sft_data.jsonl'}")
    print(f"wrote {len(rl_rows)} RL prompts  -> {out / 'rl_prompts.jsonl'}")
    print(f"data dir: {out}")


if __name__ == "__main__":
    main()
