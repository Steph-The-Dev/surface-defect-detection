from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.anomaly import MahalanobisPatchStrategy
from src.vision import (
    AdaptiveThreshold,
    CannyEdgeStrategy,
    ColorImage,
    DefectDetectionPipeline,
    DefectPolarity,
    DifferenceOfGaussiansStrategy,
    GrayImage,
    ManualThreshold,
    OtsuThreshold,
    SegmentationStrategy,
)


@dataclass(frozen=True, slots=True)
class SegmentationMetrics:
    """Pixel-level binary segmentation metrics against a ground-truth defect mask."""

    iou: float
    dice: float
    precision: float
    recall: float
    specificity: float
    pixel_accuracy: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Aggregated benchmark metrics of a SegmentationStrategy across a dataset."""

    strategy_name: str
    num_samples: int
    mean_iou: float
    mean_dice: float
    mean_precision: float
    mean_recall: float
    mean_specificity: float
    mean_pixel_accuracy: float
    per_sample: tuple[SegmentationMetrics, ...]


def evaluate_segmentation(
    predicted_mask: GrayImage,
    ground_truth_mask: GrayImage,
) -> SegmentationMetrics:
    """Computes IoU, Dice/F1, Precision, Recall, Specificity, and Accuracy for 2D masks."""
    if predicted_mask.ndim != 2 or ground_truth_mask.ndim != 2:
        raise ValueError("Both predicted_mask and ground_truth_mask must be 2D grayscale arrays.")
    if predicted_mask.shape != ground_truth_mask.shape:
        raise ValueError(
            f"Shape mismatch: predicted {predicted_mask.shape} vs. "
            f"ground truth {ground_truth_mask.shape}."
        )
    if predicted_mask.size == 0:
        raise ValueError("Masks must be non-empty.")

    pred_pos = predicted_mask > 0
    gt_pos = ground_truth_mask > 0

    tp = int(np.count_nonzero(pred_pos & gt_pos))
    fp = int(np.count_nonzero(pred_pos & ~gt_pos))
    fn = int(np.count_nonzero(~pred_pos & gt_pos))
    tn = int(np.count_nonzero(~pred_pos & ~gt_pos))
    total = tp + fp + fn + tn

    if tp == 0 and fp == 0 and fn == 0:
        iou = 1.0
        dice = 1.0
        precision = 1.0
        recall = 1.0
    else:
        union = tp + fp + fn
        iou = float(tp) / float(union) if union > 0 else 0.0
        denom_dice = 2 * tp + fp + fn
        dice = float(2 * tp) / float(denom_dice) if denom_dice > 0 else 0.0
        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0

    specificity = float(tn) / float(tn + fp) if (tn + fp) > 0 else 1.0
    pixel_accuracy = float(tp + tn) / float(total)

    return SegmentationMetrics(
        iou=iou,
        dice=dice,
        precision=precision,
        recall=recall,
        specificity=specificity,
        pixel_accuracy=pixel_accuracy,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
    )


def default_benchmark_strategies() -> dict[str, SegmentationStrategy]:
    """Returns the standard suite of classical and unsupervised anomaly strategies."""
    return {
        "Otsu (Global)": OtsuThreshold(),
        "Adaptive (Gaussian)": AdaptiveThreshold(block_size=15, c_constant=8),
        "Manual (T=150)": ManualThreshold(threshold_value=150),
        "Canny Edge": CannyEdgeStrategy(low_threshold=45, high_threshold=130, dilate_iterations=1),
        "Difference of Gaussians": DifferenceOfGaussiansStrategy(
            sigma_small=1.0,
            sigma_large=4.5,
            threshold_value=12,
        ),
        "Mahalanobis Patch (PaDiM-lite)": MahalanobisPatchStrategy(
            patch_size=7,
            z_threshold=3.5,
        ),
    }


def benchmark_strategy(
    samples: Sequence[tuple[ColorImage, GrayImage]],
    pipeline: DefectDetectionPipeline,
    strategy: SegmentationStrategy,
    strategy_name: str | None = None,
) -> BenchmarkSummary:
    """Evaluates a single pipeline + strategy pair across (image, gt_mask) pairs."""
    if not samples:
        raise ValueError("samples must contain at least one (image, ground_truth_mask) pair.")

    name = strategy_name or strategy.__class__.__name__
    metrics_list: list[SegmentationMetrics] = []
    for image, gt_mask in samples:
        res = pipeline.process(image, strategy)
        metrics_list.append(evaluate_segmentation(res.threshold_mask, gt_mask))

    n = float(len(metrics_list))
    return BenchmarkSummary(
        strategy_name=name,
        num_samples=len(metrics_list),
        mean_iou=sum(m.iou for m in metrics_list) / n,
        mean_dice=sum(m.dice for m in metrics_list) / n,
        mean_precision=sum(m.precision for m in metrics_list) / n,
        mean_recall=sum(m.recall for m in metrics_list) / n,
        mean_specificity=sum(m.specificity for m in metrics_list) / n,
        mean_pixel_accuracy=sum(m.pixel_accuracy for m in metrics_list) / n,
        per_sample=tuple(metrics_list),
    )


def benchmark_suite(
    samples: Sequence[tuple[ColorImage, GrayImage]],
    pipeline: DefectDetectionPipeline,
    strategies: Mapping[str, SegmentationStrategy] | None = None,
) -> list[BenchmarkSummary]:
    """Benchmarks multiple strategies on the same dataset, sorted by mean Dice descending."""
    chosen = strategies if strategies is not None else default_benchmark_strategies()
    summaries = [
        benchmark_strategy(samples, pipeline, strat, strategy_name=label)
        for label, strat in chosen.items()
    ]
    summaries.sort(key=lambda s: s.mean_dice, reverse=True)
    return summaries


def summaries_to_records(
    summaries: Sequence[BenchmarkSummary],
) -> list[dict[str, str | int | float]]:
    """Converts BenchmarkSummary objects to flat records for tabular display or CSV export."""
    return [
        {
            "Strategy": s.strategy_name,
            "Samples": s.num_samples,
            "Mean IoU": round(s.mean_iou, 4),
            "Mean Dice (F1)": round(s.mean_dice, 4),
            "Mean Precision": round(s.mean_precision, 4),
            "Mean Recall": round(s.mean_recall, 4),
            "Mean Specificity": round(s.mean_specificity, 4),
            "Pixel Accuracy": round(s.mean_pixel_accuracy, 4),
        }
        for s in summaries
    ]


def load_image_mask_pairs(
    images_dir: Path,
    masks_dir: Path,
) -> list[tuple[str, ColorImage, GrayImage]]:
    """Loads matching image and ground-truth mask pairs by stem from two directories."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    mask_by_stem = {
        p.stem: p for p in sorted(masks_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts
    }

    pairs: list[tuple[str, ColorImage, GrayImage]] = []
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in exts:
            continue
        mask_path = mask_by_stem.get(img_path.stem)
        if mask_path is None:
            continue

        img_raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img_raw is None or mask_raw is None:
            continue

        pairs.append(
            (
                img_path.name,
                np.asarray(img_raw, dtype=np.uint8),
                np.asarray(mask_raw, dtype=np.uint8),
            )
        )

    if not pairs:
        raise ValueError(
            f"No matching image/mask filename stems found between {images_dir} and {masks_dir}."
        )
    return pairs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark surface defect segmentation strategies against ground-truth masks.",
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of input images.")
    parser.add_argument("--masks-dir", type=Path, required=True, help="Directory of GT masks.")
    parser.add_argument(
        "--polarity",
        choices=[p.value for p in DefectPolarity],
        default=DefectPolarity.BRIGHT_ON_DARK.value,
        help="Expected defect contrast polarity.",
    )
    parser.add_argument("--use-clahe", action="store_true", help="Enable CLAHE preprocessing.")
    parser.add_argument("--use-tophat", action="store_true", help="Enable Top-Hat/Black-Hat.")
    args = parser.parse_args(argv)

    named_pairs = load_image_mask_pairs(args.images_dir, args.masks_dir)
    samples = [(img, mask) for _, img, mask in named_pairs]

    pipeline = DefectDetectionPipeline(
        polarity=DefectPolarity(args.polarity),
        use_clahe=bool(args.use_clahe),
        use_tophat=bool(args.use_tophat),
    )
    results = benchmark_suite(samples, pipeline)

    header = f"{'Strategy':<32} {'IoU':>8} {'Dice':>8} {'Prec':>8} {'Recall':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for s in results:
        print(
            f"{s.strategy_name:<32} "
            f"{s.mean_iou:>8.4f} "
            f"{s.mean_dice:>8.4f} "
            f"{s.mean_precision:>8.4f} "
            f"{s.mean_recall:>8.4f} "
            f"{s.mean_pixel_accuracy:>8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
