from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence
from mmengine.structures import PixelData

import cv2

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
    """
    이미지 개수가 max_images를 초과하면 오래된 이미지부터 삭제
    return: 삭제한 파일 개수
    """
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
    img_bgr: np.ndarray,
    out_dir: Path,
    prefix: str = "frame",
    ext: str = "png",
    max_images: int = 10,
    patterns: Sequence[str] = ["*.png"],
    keep_at_least: int = 0,
) -> Path:
    """
    이미지 저장 + 폴더 내 이미지 개수 제한
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = time.time()
    fname = (
        f"{prefix}_"
        f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(ts))}_"
        f"{int((ts % 1) * 1e6):06d}.{ext}"
    )
    out_path = out_dir / fname

    if ext.lower() in ("jpg", "jpeg"):
        ok = cv2.imwrite(
            str(out_path),
            img_bgr,
        )
    else:
        ok = cv2.imwrite(str(out_path), img_bgr)

    if not ok:
        raise RuntimeError(f"Failed to save image: {out_path}")

    # 저장 후 개수 제한 적용
    enforce_max_image_count(
        out_dir,
        max_images=max_images,
        patterns=patterns,
        keep_at_least=keep_at_least,
    )
    return out_path

def make_pseudo_gt_from_teacher(teacher_outputs, ignore_index=255):
    """
    teacher_outputs: list[SegDataSample] from teacher.test_step
    Return: list[SegDataSample] with gt_sem_seg filled as pseudo label
    """
    pseudo_samples = []
    for ts in teacher_outputs:
        # ts.pred_sem_seg.data: (1, H, W) or (H, W) depending on config
        pseudo = ts.pred_sem_seg.data
        if pseudo.dim() == 2:
            pseudo = pseudo.unsqueeze(0)  # (1, H, W)

        # clone to avoid in-place side effects
        pseudo = pseudo.long().clone()
        pseudo_samples.append(PixelData(data = pseudo))
    return pseudo_samples