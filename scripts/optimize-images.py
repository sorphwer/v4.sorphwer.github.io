#!/usr/bin/env python3
"""Convert PNG/JPG/JPEG images under public/static/images to optimized WebP."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_TARGET = Path("public/static/images")
SOURCE_EXTS = {".png", ".jpg", ".jpeg"}
SKIP_FILENAMES = {"social-banner.png"}
MAX_WIDTH = 1600


def to_kebab_stem(stem: str) -> str:
    cleaned = re.sub(r"[\s_]+", "-", stem.strip().lower())
    cleaned = re.sub(r"[^a-z0-9-]+", "-", cleaned)
    return re.sub(r"-{2,}", "-", cleaned).strip("-") or "image"


def has_non_opaque_alpha(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA"):
        alpha = img.getchannel("A")
        lo, _ = alpha.getextrema()
        return lo < 255
    if img.mode == "P" and "transparency" in img.info:
        rgba = img.convert("RGBA")
        lo, _ = rgba.getchannel("A").getextrema()
        return lo < 255
    return False


def convert_image(src: Path, dest: Path, max_width: int = MAX_WIDTH) -> tuple[tuple[int, int], tuple[int, int], int, int]:
    orig_bytes = src.stat().st_size
    with Image.open(src) as opened:
        img = ImageOps.exif_transpose(opened)
        orig_size = img.size

        if img.width > max_width:
            new_height = max(1, round(img.height * (max_width / img.width)))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)

        new_size = img.size
        keep_alpha = has_non_opaque_alpha(img)
        if keep_alpha and img.mode != "RGBA":
            img = img.convert("RGBA")
        elif not keep_alpha and img.mode != "RGB":
            img = img.convert("RGB")

        quality = 90 if new_size[0] <= 300 else 82
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="WEBP", quality=quality, method=6)

    return orig_size, new_size, orig_bytes, dest.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PNG/JPG assets to optimized WebP.")
    parser.add_argument(
        "target",
        nargs="?",
        default=str(DEFAULT_TARGET),
        help="Directory or image file to optimize (default: public/static/images)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=MAX_WIDTH,
        help=f"Maximum pixel width before downscaling (default: {MAX_WIDTH})",
    )
    parser.add_argument(
        "--delete-originals",
        action="store_true",
        help="Delete source PNG/JPG files after successful WebP conversion",
    )
    args = parser.parse_args()

    target = Path(args.target)
    if not target.exists():
        print(f"Target does not exist: {target}", file=sys.stderr)
        return 1

    files = (
        [target]
        if target.is_file()
        else sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SOURCE_EXTS)
    )

    total_before = 0
    total_after = 0
    converted = 0

    for src in files:
        if (
            src.name.lower() in SKIP_FILENAMES
            or src.name.lower().endswith(".depth.png")
            or src.suffix.lower() not in SOURCE_EXTS
        ):
            continue
        dest = src.with_name(f"{to_kebab_stem(src.stem)}.webp")
        orig_size, new_size, before_b, after_b = convert_image(src, dest, max_width=args.max_width)
        total_before += before_b
        total_after += after_b
        converted += 1
        print(
            f"{src.as_posix()} -> {dest.as_posix()} | "
            f"{orig_size[0]}x{orig_size[1]} -> {new_size[0]}x{new_size[1]} | "
            f"{before_b / 1024:.1f}KB -> {after_b / 1024:.1f}KB"
        )
        if args.delete_originals and src.resolve() != dest.resolve():
            src.unlink()

    if converted == 0:
        print(f"No PNG/JPG files to optimize under {target.as_posix()}.")
    else:
        saved_kb = (total_before - total_after) / 1024
        print(
            f"Converted {converted} file(s): "
            f"{total_before / 1024:.1f}KB -> {total_after / 1024:.1f}KB (saved {saved_kb:.1f}KB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
