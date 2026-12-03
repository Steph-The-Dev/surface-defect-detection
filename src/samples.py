from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.vision import ColorImage, DefectPolarity, GrayImage


@dataclass(frozen=True, slots=True)
class SampleSurface:
    """Bundled or synthetic surface inspection sample with optional ground-truth mask."""

    name: str
    description: str
    recommended_polarity: DefectPolarity
    image: ColorImage
    ground_truth_mask: GrayImage | None = None


def _brushed_metal_base(height: int, width: int, base_gray: int, seed: int) -> GrayImage:
    """Generates a deterministic brushed-metal grayscale background with subtle sensor noise."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=4.0, size=(height, width)).astype(np.float32)
    # Horizontal motion blur mimics directional brushed steel grain
    streaks = cv2.GaussianBlur(noise, (15, 1), sigmaX=4.0, sigmaY=0.5)
    fine_noise = rng.normal(loc=0.0, scale=1.2, size=(height, width)).astype(np.float32)
    surface = np.clip(float(base_gray) + streaks * 2.2 + fine_noise, 0.0, 255.0)
    return np.asarray(np.round(surface), dtype=np.uint8)


def create_synthetic_benchmark_samples(size: int = 220) -> list[SampleSurface]:
    """Creates deterministic industrial test surfaces paired with exact ground-truth masks."""
    h = w = size

    # 1. Brushed dark steel with bright scratches & compact bright burr/spatter
    base1 = _brushed_metal_base(h, w, base_gray=72, seed=42)
    gt1 = np.zeros((h, w), dtype=np.uint8)
    defects1 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(defects1, (25, 55), (185, 72), 155, thickness=2)
    cv2.line(defects1, (40, 145), (150, 132), 140, thickness=2)
    cv2.circle(defects1, (165, 165), 9, 150, thickness=-1)
    gt1 = np.where(defects1 > 0, np.uint8(255), np.uint8(0))
    img1_gray = np.clip(base1.astype(np.int16) + defects1.astype(np.int16), 0, 255).astype(np.uint8)
    img1 = np.asarray(cv2.cvtColor(img1_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 2. Unevenly illuminated surface (strong gradient) with bright hairline scratch + pit
    base2 = _brushed_metal_base(h, w, base_gray=85, seed=101)
    x_grad = np.linspace(-38.0, 42.0, w, dtype=np.float32)[np.newaxis, :]
    y_grad = np.linspace(-20.0, 25.0, h, dtype=np.float32)[:, np.newaxis]
    lit2 = np.clip(base2.astype(np.float32) + x_grad + y_grad, 15.0, 220.0)
    defects2 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(defects2, (20, 180), (195, 45), 115, thickness=2)
    cv2.circle(defects2, (70, 75), 8, 120, thickness=-1)
    gt2: GrayImage = np.where(defects2 > 0, np.uint8(255), np.uint8(0))
    img2_gray = np.clip(lit2 + defects2.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    img2 = np.asarray(cv2.cvtColor(img2_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 3. Clean defect-free reference surface (tests false-positive suppression)
    base3 = _brushed_metal_base(h, w, base_gray=95, seed=202)
    gt3 = np.zeros((h, w), dtype=np.uint8)
    img3 = np.asarray(cv2.cvtColor(base3, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    return [
        SampleSurface(
            name="Brushed Steel: Scratches + Pit (Synthetic + GT)",
            description="Dark brushed steel with two linear scratches and one circular defect.",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            image=img1,
            ground_truth_mask=gt1,
        ),
        SampleSurface(
            name="Uneven Lighting + Diagonal Scratch (Synthetic + GT)",
            description="Strong illumination gradient demonstrating Top-Hat / Adaptive advantage.",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            image=img2,
            ground_truth_mask=gt2,
        ),
        SampleSurface(
            name="Clean Reference Surface (Synthetic + GT)",
            description="Intact brushed metal without defects (expected verdict: PASS).",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            image=img3,
            ground_truth_mask=gt3,
        ),
    ]


def load_sample_gallery(assets_dir: Path | None = None) -> list[SampleSurface]:
    """Loads the bundled real scratch image (if present) alongside synthetic GT samples."""
    resolved_assets = (
        assets_dir if assets_dir is not None else Path(__file__).resolve().parents[1] / "assets"
    )
    gallery: list[SampleSurface] = []

    scratch_path = resolved_assets / "sample_scratch.jpg"
    if scratch_path.is_file():
        raw = cv2.imread(str(scratch_path), cv2.IMREAD_COLOR)
        if raw is not None and raw.size > 0:
            gallery.append(
                SampleSurface(
                    name="Bundled Steel Scratch (assets/sample_scratch.jpg)",
                    description="Reference metallic surface with horizontal bright scratches.",
                    recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
                    image=np.asarray(raw, dtype=np.uint8),
                    ground_truth_mask=None,
                )
            )

    gallery.extend(create_synthetic_benchmark_samples())
    return gallery
