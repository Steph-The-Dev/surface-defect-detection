from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluate import (
    benchmark_suite,
    evaluate_segmentation,
    summaries_to_records,
)
from src.evaluate import (
    main as evaluate_cli_main,
)
from src.samples import (
    create_synthetic_benchmark_samples,
    export_sample_assets,
    get_benchmark_pairs,
    load_sample_gallery,
)
from src.vision import DefectDetectionPipeline, DefectPolarity


def test_evaluate_segmentation_metrics_exact_partial_and_empty() -> None:
    gt = np.zeros((10, 10), dtype=np.uint8)
    pred = np.zeros((10, 10), dtype=np.uint8)

    # Both empty -> perfect score on defect-free surface
    empty_metrics = evaluate_segmentation(pred, gt)
    assert empty_metrics.iou == 1.0
    assert empty_metrics.dice == 1.0
    assert empty_metrics.pixel_accuracy == 1.0

    # Partial overlap: GT has 20 px, Pred has 20 px, intersection has 10 px -> union = 30
    gt[0:2, 0:10] = 255
    pred[1:3, 0:10] = 255
    partial = evaluate_segmentation(pred, gt)
    assert partial.true_positives == 10
    assert partial.false_positives == 10
    assert partial.false_negatives == 10
    assert partial.true_negatives == 70
    assert partial.iou == pytest.approx(10.0 / 30.0)
    assert partial.dice == pytest.approx(20.0 / 40.0)
    assert partial.precision == pytest.approx(0.5)
    assert partial.recall == pytest.approx(0.5)

    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_segmentation(pred, np.zeros((12, 12), dtype=np.uint8))


def test_benchmark_suite_and_sample_gallery(tmp_path: Path) -> None:
    exported = export_sample_assets(assets_dir=tmp_path)
    assert len(exported) == 10

    gallery = load_sample_gallery()
    assert len(gallery) == 6

    all_synth = create_synthetic_benchmark_samples(size=160)
    assert len(all_synth) == 5

    pairs = get_benchmark_pairs(polarity=DefectPolarity.BRIGHT_ON_DARK, size=160)
    assert len(pairs) == 3

    pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        min_defect_area=6.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
        use_tophat=True,
        tophat_kernel_size=15,
    )
    summaries = benchmark_suite(pairs, pipeline)
    assert len(summaries) == 6
    # Sorted descending by mean_dice
    assert summaries[0].mean_dice >= summaries[-1].mean_dice
    assert summaries[0].mean_dice > 0.65

    records = summaries_to_records(summaries)
    assert len(records) == 6
    assert "Mean Dice (F1)" in records[0]


def test_evaluate_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    imgs_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    imgs_dir.mkdir()
    masks_dir.mkdir()

    synth = [
        s
        for s in create_synthetic_benchmark_samples(size=120)
        if s.recommended_polarity == DefectPolarity.BRIGHT_ON_DARK
    ]
    for idx, sample in enumerate(synth):
        if sample.ground_truth_mask is not None:
            cv2.imwrite(str(imgs_dir / f"part_{idx}.png"), sample.image)
            cv2.imwrite(str(masks_dir / f"part_{idx}.png"), sample.ground_truth_mask)

    exit_code = evaluate_cli_main(
        [
            "--images-dir",
            str(imgs_dir),
            "--masks-dir",
            str(masks_dir),
            "--use-tophat",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Strategy" in captured.out
    assert "Mahalanobis Patch" in captured.out
