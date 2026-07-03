#!/usr/bin/env python3
"""Patch reader-facing Korean subtitles into report figure PNGs."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FIGURE_DIR = Path("/DATA/castle/projects/make_llm/results/09_figures")
FONT = Path("/DATA/castle/common/cache/fonts/NotoSansCJKkr-Regular.otf")

PATCHES = [
    (
        FIGURE_DIR / "v0_0_9_pretrain_source_records_pie_ko.png",
        "토큰화/필터링 이전, 원천 그룹별 입력 레코드 수 기준",
    ),
    (
        FIGURE_DIR / "v0_0_9_pretrain_token_ratio_pie_ko.png",
        "안전 필터, 중복 제거, 상한 적용, 토큰 패킹 이후 기준",
    ),
]


def patch_png(path: Path, subtitle: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    if not FONT.exists():
        raise FileNotFoundError(FONT)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = path.with_name(f"{path.stem}_subtitle_backup_{stamp}{path.suffix}")
    shutil.copy2(path, backup)

    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 22)

    # The original SVG subtitle baseline is y=104. Clear only that line.
    draw.rectangle((55, 82, 920, 116), fill=(255, 255, 255))
    draw.text((60, 84), subtitle, font=font, fill=(85, 85, 85))
    image.save(path)
    return backup


def main() -> None:
    for path, subtitle in PATCHES:
        backup = patch_png(path, subtitle)
        print(f"patched={path}")
        print(f"backup={backup}")


if __name__ == "__main__":
    main()
