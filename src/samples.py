from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.vision import ColorImage, DefectPolarity, GrayImage


@dataclass(frozen=True, slots=True)
class SampleSurface:
    """Bundled or synthetic surface inspection sample with recommended pipeline preset."""

    key: str
    name: str
    description: str
    recommended_polarity: DefectPolarity
    recommended_tophat: bool
    image: ColorImage
    ground_truth_mask: GrayImage | None = None


def _brushed_metal_base(
    height: int,
    width: int,
    base_gray: int,
    seed: int,
    vertical_grain: bool = False,
) -> GrayImage:
    """Generates a deterministic brushed-metal grayscale texture with realistic grain."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=4.5, size=(height, width)).astype(np.float32)
    ksize = (1, 17) if vertical_grain else (17, 1)
    sx, sy = (0.6, 4.5) if vertical_grain else (4.5, 0.6)
    streaks = cv2.GaussianBlur(noise, ksize, sigmaX=sx, sigmaY=sy)
    fine_noise = rng.normal(loc=0.0, scale=1.3, size=(height, width)).astype(np.float32)
    surface = np.clip(float(base_gray) + streaks * 2.3 + fine_noise, 0.0, 255.0)
    return np.asarray(np.round(surface), dtype=np.uint8)


def create_synthetic_benchmark_samples(size: int = 256) -> list[SampleSurface]:
    """Creates realistic industrial test surfaces paired with exact ground-truth masks."""
    h = w = size

    # 1. Brushed dark steel with bright scratches & weld spatter (BRIGHT_ON_DARK)
    base1 = _brushed_metal_base(h, w, base_gray=70, seed=42)
    defects1 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(defects1, (25, 60), (220, 82), 155, thickness=2)
    cv2.line(defects1, (45, 168), (175, 152), 140, thickness=2)
    cv2.circle(defects1, (195, 190), 10, 150, thickness=-1)
    gt1: GrayImage = np.where(defects1 > 0, np.uint8(255), np.uint8(0))
    img1_gray = np.clip(base1.astype(np.int16) + defects1.astype(np.int16), 0, 255).astype(np.uint8)
    img1 = np.asarray(cv2.cvtColor(img1_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 2. Bright anodized aluminum with dark corrosion pits & micro-crack (DARK_ON_LIGHT)
    base2 = _brushed_metal_base(h, w, base_gray=205, seed=77, vertical_grain=True)
    defects2 = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(defects2, (70, 75), 11, 145, thickness=-1)
    cv2.circle(defects2, (175, 120), 8, 135, thickness=-1)
    cv2.circle(defects2, (120, 195), 6, 130, thickness=-1)
    cv2.line(defects2, (55, 160), (145, 140), 140, thickness=2)
    gt2: GrayImage = np.where(defects2 > 0, np.uint8(255), np.uint8(0))
    img2_gray = np.clip(base2.astype(np.int16) - defects2.astype(np.int16), 0, 255).astype(np.uint8)
    img2 = np.asarray(cv2.cvtColor(img2_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 3. Heavy illumination gradient + diagonal bright hairline crack (BRIGHT_ON_DARK + Top-Hat)
    base3 = _brushed_metal_base(h, w, base_gray=90, seed=101)
    x_grad = np.linspace(-42.0, 48.0, w, dtype=np.float32)[np.newaxis, :]
    y_grad = np.linspace(-22.0, 28.0, h, dtype=np.float32)[:, np.newaxis]
    lit3 = np.clip(base3.astype(np.float32) + x_grad + y_grad, 15.0, 220.0)
    defects3 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(defects3, (25, 215), (225, 45), 115, thickness=2)
    cv2.circle(defects3, (80, 85), 9, 120, thickness=-1)
    gt3: GrayImage = np.where(defects3 > 0, np.uint8(255), np.uint8(0))
    img3_gray = np.clip(lit3 + defects3.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    img3 = np.asarray(cv2.cvtColor(img3_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 4. Dual-polarity milled steel: bright abrasion scratch + dark slag inclusion (BOTH)
    base4 = _brushed_metal_base(h, w, base_gray=128, seed=303)
    bright4 = np.zeros((h, w), dtype=np.int16)
    dark4 = np.zeros((h, w), dtype=np.int16)
    cv2.line(bright4, (30, 55), (220, 95), 115, thickness=3)
    cv2.circle(dark4, (95, 175), 13, 105, thickness=-1)
    cv2.ellipse(dark4, (185, 165), (16, 8), 25, 0, 360, 100, thickness=-1)
    gt4: GrayImage = np.where((bright4 > 0) | (dark4 > 0), np.uint8(255), np.uint8(0))
    img4_gray = np.clip(base4.astype(np.int16) + bright4 - dark4, 0, 255).astype(np.uint8)
    img4 = np.asarray(cv2.cvtColor(img4_gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    # 5. Clean defect-free reference surface (PASS)
    base5 = _brushed_metal_base(h, w, base_gray=105, seed=202)
    gt5 = np.zeros((h, w), dtype=np.uint8)
    img5 = np.asarray(cv2.cvtColor(base5, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    return [
        SampleSurface(
            key="steel_scratches_gt",
            name="Brushed Steel: Scratches & Spatter",
            description="Dark brushed steel with two linear scratches and a round spatter.",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            recommended_tophat=False,
            image=img1,
            ground_truth_mask=gt1,
        ),
        SampleSurface(
            key="aluminum_dark_pits",
            name="Bright Aluminum: Dark Pits & Crack",
            description="Bright vertical-grain aluminum with dark corrosion pits and a crack.",
            recommended_polarity=DefectPolarity.DARK_ON_LIGHT,
            recommended_tophat=False,
            image=img2,
            ground_truth_mask=gt2,
        ),
        SampleSurface(
            key="uneven_glare_crack",
            name="Uneven Lighting: Glare + Scratch",
            description="Strong lighting gradient — highlights Top-Hat & Adaptive advantages.",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            recommended_tophat=True,
            image=img3,
            ground_truth_mask=gt3,
        ),
        SampleSurface(
            key="dual_polarity_milled",
            name="Dual Polarity: Scratch + Slag Pit",
            description="Mid-gray milled steel with both a bright scratch and dark inclusions.",
            recommended_polarity=DefectPolarity.BOTH,
            recommended_tophat=False,
            image=img4,
            ground_truth_mask=gt4,
        ),
        SampleSurface(
            key="clean_reference",
            name="Clean Brushed Metal (PASS)",
            description="Intact defect-free brushed metal reference surface.",
            recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
            recommended_tophat=False,
            image=img5,
            ground_truth_mask=gt5,
        ),
    ]


def get_benchmark_pairs(
    polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    size: int = 220,
) -> list[tuple[ColorImage, GrayImage]]:
    """Returns synthetic (image, ground_truth_mask) pairs matching the requested polarity."""
    samples = create_synthetic_benchmark_samples(size=size)
    pairs: list[tuple[ColorImage, GrayImage]] = []
    for sample in samples:
        if sample.ground_truth_mask is None:
            continue
        is_clean = int(np.count_nonzero(sample.ground_truth_mask)) == 0
        if is_clean or polarity == DefectPolarity.BOTH or sample.recommended_polarity == polarity:
            pairs.append((sample.image, sample.ground_truth_mask))
    return pairs


def export_sample_assets(assets_dir: Path | None = None) -> list[Path]:
    """Materializes synthetic sample images and ground-truth masks into assets/samples/."""
    resolved = (
        assets_dir if assets_dir is not None else Path(__file__).resolve().parents[1] / "assets"
    )
    img_dir = resolved / "samples"
    mask_dir = resolved / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for sample in create_synthetic_benchmark_samples():
        img_path = img_dir / f"{sample.key}.png"
        cv2.imwrite(str(img_path), sample.image)
        written.append(img_path)
        if sample.ground_truth_mask is not None:
            mask_path = mask_dir / f"{sample.key}.png"
            cv2.imwrite(str(mask_path), sample.ground_truth_mask)
            written.append(mask_path)
    return written


def load_sample_gallery(assets_dir: Path | None = None) -> list[SampleSurface]:
    """Loads bundled real steel scratch asset alongside disk/synthetic industrial samples."""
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
                    key="real_steel_scratch",
                    name="Real Steel Scratches (NEU-style)",
                    description="Real rolled steel surface with horizontal bright scratches.",
                    recommended_polarity=DefectPolarity.BRIGHT_ON_DARK,
                    recommended_tophat=True,
                    image=np.asarray(raw, dtype=np.uint8),
                    ground_truth_mask=None,
                )
            )

    samples_dir = resolved_assets / "samples"
    masks_dir = resolved_assets / "masks"
    for synth in create_synthetic_benchmark_samples():
        disk_img_path = samples_dir / f"{synth.key}.png"
        disk_mask_path = masks_dir / f"{synth.key}.png"
        img = synth.image
        gt = synth.ground_truth_mask

        if disk_img_path.is_file():
            loaded_img = cv2.imread(str(disk_img_path), cv2.IMREAD_COLOR)
            if loaded_img is not None and loaded_img.size > 0:
                img = np.asarray(loaded_img, dtype=np.uint8)
        if disk_mask_path.is_file():
            loaded_mask = cv2.imread(str(disk_mask_path), cv2.IMREAD_GRAYSCALE)
            if loaded_mask is not None and loaded_mask.size > 0:
                gt = np.asarray(loaded_mask, dtype=np.uint8)

        gallery.append(
            SampleSurface(
                key=synth.key,
                name=synth.name,
                description=synth.description,
                recommended_polarity=synth.recommended_polarity,
                recommended_tophat=synth.recommended_tophat,
                image=img,
                ground_truth_mask=gt,
            )
        )

    return gallery
