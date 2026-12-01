from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import core


PROJECT_DIR = Path(__file__).resolve().parent
LEGACY_SCRIPT = PROJECT_DIR / "process_gold.py"
OUTPUT_NAMES = ("composite.png", "lineart_binarized.png", "gold_mask.png")


def _make_source(path: Path) -> Path:
    """Create an input with pure yellow, black/white, AA, and HSV-only gold pixels."""
    image = np.full((24, 24, 3), 255, dtype=np.uint8)
    image[2:9, 2:9] = (255, 215, 0)
    image[5, 9] = (230, 180, 170)  # Adjacent pale AA pixel, outside both core masks.
    image[10:12, 15:17] = (180, 145, 30)  # HSV hit, but not an RGB hit.
    image[15:17, :] = 0
    image[12, 0] = (130, 130, 130)  # Distinguishes thresholds 140 and 120.
    Image.fromarray(image, mode="RGB").save(path)
    return path


def _run_legacy(src: Path, old_dir: Path, mode: str = "all", no_aa: bool = False) -> None:
    old_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(LEGACY_SCRIPT), "--src", str(src), "--mode", mode]
    if no_aa:
        command.append("--no-aa")
    subprocess.run(command, cwd=PROJECT_DIR, check=True, capture_output=True)
    for name in OUTPUT_NAMES:
        shutil.copy2(src.parent / name, old_dir / name)


def _save_new(outputs: tuple[np.ndarray, np.ndarray, np.ndarray, str], new_dir: Path) -> None:
    new_dir.mkdir(parents=True, exist_ok=True)
    composite, lineart_rgb, gold_mask, _report = outputs
    for name, image in zip(OUTPUT_NAMES, (composite, lineart_rgb, gold_mask)):
        Image.fromarray(image).save(new_dir / name)


def _assert_byte_exact(old_dir: Path, new_dir: Path) -> None:
    for name in OUTPUT_NAMES:
        assert (old_dir / name).read_bytes() == (new_dir / name).read_bytes(), name


def _compare_with_legacy(tmp_path: Path, *, mode: str = "all", no_aa: bool = False) -> None:
    src = _make_source(tmp_path / "source.png")
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    _run_legacy(src, old_dir, mode=mode, no_aa=no_aa)
    outputs = core.process(src, mode=mode, no_aa=no_aa)
    _save_new(outputs, new_dir)
    _assert_byte_exact(old_dir, new_dir)


def test_default_outputs_match_legacy_byte_for_byte(tmp_path: Path) -> None:
    _compare_with_legacy(tmp_path)


def test_bright_mode_matches_legacy_byte_for_byte(tmp_path: Path) -> None:
    _compare_with_legacy(tmp_path, mode="bright")


def test_no_aa_matches_legacy_byte_for_byte(tmp_path: Path) -> None:
    _compare_with_legacy(tmp_path, no_aa=True)


def test_threshold_120_changes_binary_threshold_only(tmp_path: Path) -> None:
    src = _make_source(tmp_path / "source.png")
    default = core.process(src)
    lower_threshold = core.process(src, threshold=120)

    assert np.array_equal(lower_threshold[2], default[2])
    assert tuple(default[0][12, 0]) == (0, 0, 0)
    assert tuple(lower_threshold[0][12, 0]) == (255, 255, 255)
    assert tuple(default[1][12, 0]) == (0, 0, 0)
    assert tuple(lower_threshold[1][12, 0]) == (255, 255, 255)


def test_invalid_mode_raises_value_error(tmp_path: Path) -> None:
    src = _make_source(tmp_path / "source.png")
    with pytest.raises(ValueError, match="mode"):
        core.process(src, mode="invalid")
