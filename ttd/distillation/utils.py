from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence
from mmengine.structures import PixelData

import cv2
import numpy as np

def _list_images_sorted_by_mtime(
    folder: Path,
    patterns: Sequence[str] = ("*.jpg", "*.png"),
) -> list[Path]:
    files: list[Path] = []
    for pat in patterns:
        files.extend([p for p in folder.glob(pat) if p.is_file()])
    files.sort(key=lambda p: p.stat().st_mtime)
    return files

def enforce_max_image_count(
    folder: str | Path,
    max_images: int,
    patterns: Sequence[str],
    keep_at_least: int = 0,
) -> int:
    folder = Path(folder)
    if not folder.exists():
        return 0

    files = _list_images_sorted_by_mtime(folder, patterns)
    deleted = 0

    while len(files) > max(max_images, keep_at_least):
        victim = files.pop(0)
        try:
            victim.unlink()
            deleted += 1
        except FileNotFoundError:
            pass

    return deleted


def save_image_with_count_cap(
    jpeg_bytes: bytes,
    out_dir: Path,
    prefix: str = "frame",
    ext: str = "jpg",
    max_images: int = 10,
    patterns: Sequence[str] = ["*.jpg"],
    keep_at_least: int = 0,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = time.time()
    fname = (
        f"{prefix}_"
        f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(ts))}_"
        f"{int((ts % 1) * 1e6):06d}.{ext}"
    )
    out_path = out_dir / fname

    try:
        with open(out_path, 'wb') as f:
            f.write(jpeg_bytes)
    except Exception as e:
        raise RuntimeError(f"Failed to save image: {out_path} \nError: {e}")

    enforce_max_image_count(
        out_dir,
        max_images=max_images,
        patterns=patterns,
        keep_at_least=keep_at_least,
    )
    return out_path

def make_pseudo_gt_from_teacher(teacher_outputs, ignore_index=255):
    pseudo_samples = []
    for ts in teacher_outputs:
        pseudo = ts.pred_sem_seg.data
        if pseudo.dim() == 2:
            pseudo = pseudo.unsqueeze(0)  # (1, H, W)

        pseudo = pseudo.long().clone()
        pseudo_samples.append(PixelData(data = pseudo))
    return pseudo_samples
