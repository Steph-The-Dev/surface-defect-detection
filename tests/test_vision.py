from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision import (
    AdaptiveThreshold,
    CannyEdgeStrategy,
    ColorImage,
    DefectClass,
    DefectDetectionPipeline,
    DefectPolarity,
    DifferenceOfGaussiansStrategy,
    ManualThreshold,
    OtsuThreshold,
    QualityGate,
    regions_to_records,
)


@pytest.fixture
def bright_defect_image() -> ColorImage:
    """100x100 black surface (0) with a 20x20 white square defect (400 px = 4.0%)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[40:60, 40:60] = 255
    return img


@pytest.fixture
def dark_defect_image() -> ColorImage:
    """100x100 white surface (255) with a 20x20 black square defect (400 px = 4.0%)."""
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    img[40:60, 40:60] = 0
    return img


@pytest.fixture
def blank_white_image() -> ColorImage:
    """100x100 uniform white surface without defects."""
    return np.full((100, 100, 3), 255, dtype=np.uint8)


@pytest.fixture
def blank_black_image() -> ColorImage:
    """100x100 uniform black surface without defects."""
    return np.zeros((100, 100, 3), dtype=np.uint8)


def test_manual_threshold_bright_and_dark(
    bright_defect_image: ColorImage,
    dark_defect_image: ColorImage,
) -> None:
    strategy = ManualThreshold(threshold_value=127)

    gray_bright = np.asarray(cv2.cvtColor(bright_defect_image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    mask_bright, val_bright = strategy.apply(gray_bright, polarity=DefectPolarity.BRIGHT_ON_DARK)
    assert val_bright == 127.0
    assert mask_bright.shape == (100, 100)
    assert int(cv2.countNonZero(mask_bright)) == 400

    gray_dark = np.asarray(cv2.cvtColor(dark_defect_image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    mask_dark, val_dark = strategy.apply(gray_dark, polarity=DefectPolarity.DARK_ON_LIGHT)
    assert val_dark == 127.0
    assert int(cv2.countNonZero(mask_dark)) == 400


def test_manual_threshold_zero_value(bright_defect_image: ColorImage) -> None:
    strategy = ManualThreshold(threshold_value=0)
    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=1.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    result = pipeline.process(bright_defect_image, strategy)
    assert result.applied_threshold == 0.0
    assert result.defect_percentage == pytest.approx(4.0)
    assert result.contours_found == 1


def test_pipeline_bright_and_dark_detection(
    bright_defect_image: ColorImage,
    dark_defect_image: ColorImage,
) -> None:
    bright_pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    bright_res = bright_pipeline.process(bright_defect_image, OtsuThreshold())
    assert 3.0 <= bright_res.defect_percentage <= 5.0
    assert bright_res.contours_found == 1
    assert bright_res.applied_threshold is not None

    dark_pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        polarity=DefectPolarity.DARK_ON_LIGHT,
    )
    dark_res = dark_pipeline.process(dark_defect_image, OtsuThreshold())
    assert 3.0 <= dark_res.defect_percentage <= 5.0
    assert dark_res.contours_found == 1
    assert dark_res.applied_threshold is not None


def test_dual_polarity_both_detects_bright_and_dark_simultaneously() -> None:
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    img[20:24, 20:80] = 245  # Bright scratch
    img[75:90, 75:90] = 10  # Dark pit

    pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        min_defect_area=10.0,
        polarity=DefectPolarity.BOTH,
    )
    for strat in (
        OtsuThreshold(),
        ManualThreshold(threshold_value=50),
        AdaptiveThreshold(block_size=25, c_constant=15),
        DifferenceOfGaussiansStrategy(sigma_small=1.0, sigma_large=6.0, threshold_value=15),
    ):
        res = pipeline.process(img, strat)
        assert res.contours_found == 2


@pytest.mark.parametrize(
    "polarity",
    [DefectPolarity.BRIGHT_ON_DARK, DefectPolarity.DARK_ON_LIGHT, DefectPolarity.BOTH],
)
def test_pipeline_uniform_surfaces_have_zero_defects(
    blank_white_image: ColorImage,
    blank_black_image: ColorImage,
    polarity: DefectPolarity,
) -> None:
    pipeline = DefectDetectionPipeline(polarity=polarity)
    for uniform_img in (blank_white_image, blank_black_image):
        otsu_res = pipeline.process(uniform_img, OtsuThreshold())
        assert otsu_res.defect_percentage == 0.0
        assert otsu_res.contours_found == 0

        adapt_res = pipeline.process(uniform_img, AdaptiveThreshold(block_size=11, c_constant=5))
        assert adapt_res.defect_percentage == 0.0
        assert adapt_res.contours_found == 0
        assert adapt_res.applied_threshold is None


def test_clahe_and_tophat_remove_strong_illumination_gradient() -> None:
    # Strong horizontal brightness ramp (30 -> 210) with a subtle +55 scratch
    ramp = np.linspace(30.0, 210.0, 160, dtype=np.float32)[np.newaxis, :]
    base = np.repeat(ramp, 160, axis=0)
    base[78:82, 30:130] = np.clip(base[78:82, 30:130] + 55.0, 0.0, 255.0)
    img = np.asarray(cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        min_defect_area=15.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
        use_clahe=True,
        clahe_clip_limit=2.0,
        use_tophat=True,
        tophat_kernel_size=15,
    )
    res = pipeline.process(img, ManualThreshold(threshold_value=25))
    assert res.contours_found == 1
    assert 0.5 < res.defect_percentage < 5.0

    # Also verify Black-Hat path for DARK_ON_LIGHT
    dark_base = np.repeat(ramp, 160, axis=0)
    dark_base[78:82, 30:130] = np.clip(dark_base[78:82, 30:130] - 55.0, 0.0, 255.0)
    dark_img = np.asarray(
        cv2.cvtColor(dark_base.astype(np.uint8), cv2.COLOR_GRAY2BGR), dtype=np.uint8
    )
    dark_pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        min_defect_area=15.0,
        polarity=DefectPolarity.DARK_ON_LIGHT,
        use_tophat=True,
        tophat_kernel_size=15,
    )
    dark_res = dark_pipeline.process(dark_img, ManualThreshold(threshold_value=25))
    assert dark_res.contours_found == 1


def test_canny_and_dog_strategies(bright_defect_image: ColorImage) -> None:
    pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    canny_res = pipeline.process(
        bright_defect_image,
        CannyEdgeStrategy(low_threshold=40, high_threshold=120, dilate_iterations=1),
    )
    assert canny_res.contours_found >= 1
    assert canny_res.anomaly_heatmap is None

    dog_res = pipeline.process(
        bright_defect_image,
        DifferenceOfGaussiansStrategy(sigma_small=1.0, sigma_large=4.0, threshold_value=15),
    )
    assert dog_res.contours_found >= 1
    assert dog_res.anomaly_heatmap is not None
    assert dog_res.anomaly_heatmap.shape == (100, 100, 3)


def test_geometric_classification_and_calibration() -> None:
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    # 1. Elongated scratch (3x60 px)
    img[20:23, 20:80] = 255
    # 2. Compact circular pit (radius 10)
    cv2.circle(img, (45, 110), 10, (255, 255, 255), thickness=-1)
    # 3. Irregular hollow C-shaped spalling (low solidity, low aspect ratio)
    img[95:130, 105:140] = 255
    img[103:122, 115:140] = 0

    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=10.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
        mm_per_pixel=0.1,
    )
    res = pipeline.process(img, ManualThreshold(threshold_value=127))
    assert len(res.regions) == 3
    assert res.total_defect_area_mm2 is not None

    classes = {r.defect_type for r in res.regions}
    assert DefectClass.SCRATCH in classes
    assert DefectClass.PIT_DENT in classes
    assert DefectClass.IRREGULAR in classes

    records = regions_to_records(res.regions)
    assert len(records) == 3
    assert all(rec["area_mm2"] is not None for rec in records)


def test_quality_gate_verdict_rules(bright_defect_image: ColorImage) -> None:
    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
        mm_per_pixel=0.5,
    )
    res = pipeline.process(bright_defect_image, ManualThreshold(threshold_value=127))
    # 400 px * (0.5 mm/px)^2 = 100.0 mm^2; defect_percentage = 4.0%

    pass_gate = QualityGate(
        max_defect_percentage=5.0,
        max_single_defect_area=150.0,
        max_defect_count=2,
        area_in_mm2=True,
    )
    assert pass_gate.evaluate(res).passed is True

    fail_gate = QualityGate(
        max_defect_percentage=2.0,
        max_single_defect_area=50.0,
        max_defect_count=0,
        area_in_mm2=True,
    )
    verdict = fail_gate.evaluate(res)
    assert verdict.passed is False
    assert len(verdict.reasons) == 3


def test_morphological_opening_removes_isolated_noise(bright_defect_image: ColorImage) -> None:
    noisy_img = bright_defect_image.copy()
    noisy_img[10, 10] = (255, 255, 255)
    noisy_img[85, 85] = (255, 255, 255)
    strategy = ManualThreshold(threshold_value=127)

    unfiltered = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=1.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    ).process(noisy_img, strategy)
    assert unfiltered.contours_found == 3

    cleaned = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=3,
        min_defect_area=1.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    ).process(noisy_img, strategy)
    assert cleaned.contours_found == 1
    assert cleaned.defect_percentage == pytest.approx(4.0)


def test_min_defect_area_synchronizes_mask_percentage_and_count() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:13, 10:13] = 255
    img[40:60, 40:60] = 255
    strategy = ManualThreshold(threshold_value=127)

    keep_main = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=50.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    ).process(img, strategy)
    assert keep_main.contours_found == 1
    assert keep_main.defect_percentage == pytest.approx(4.0)
    assert int(cv2.countNonZero(keep_main.threshold_mask)) == 400

    reject_all = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=500.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    ).process(img, strategy)
    assert reject_all.contours_found == 0
    assert reject_all.defect_percentage == 0.0
    assert int(cv2.countNonZero(reject_all.threshold_mask)) == 0


def test_one_pixel_thin_scratch_is_detected() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[50, 20:70] = 255

    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=10.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    result = pipeline.process(img, ManualThreshold(threshold_value=127))
    assert result.contours_found == 1
    assert result.defect_percentage == pytest.approx(0.5)
    assert result.regions[0].defect_type == DefectClass.SCRATCH


def test_grayscale_and_bgra_inputs_supported() -> None:
    gray = np.zeros((50, 50), dtype=np.uint8)
    gray[20:30, 20:30] = 255
    bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)

    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    strategy = ManualThreshold(threshold_value=127)

    gray_res = pipeline.process(np.asarray(gray, dtype=np.uint8), strategy)
    assert gray_res.result_image.shape == (50, 50, 3)
    assert gray_res.contours_found == 1

    bgra_res = pipeline.process(np.asarray(bgra, dtype=np.uint8), strategy)
    assert bgra_res.result_image.shape == (50, 50, 3)
    assert bgra_res.contours_found == 1


def test_invalid_parameters_and_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="block_size"):
        AdaptiveThreshold(block_size=1)

    with pytest.raises(ValueError, match="threshold_value"):
        ManualThreshold(threshold_value=300)

    with pytest.raises(ValueError, match="low_threshold"):
        CannyEdgeStrategy(low_threshold=100, high_threshold=50)

    with pytest.raises(ValueError, match="sigma_small"):
        DifferenceOfGaussiansStrategy(sigma_small=5.0, sigma_large=2.0)

    with pytest.raises(ValueError, match="blur_kernel"):
        DefectDetectionPipeline(blur_kernel=0)

    with pytest.raises(ValueError, match="mm_per_pixel"):
        DefectDetectionPipeline(mm_per_pixel=-0.1)

    pipeline = DefectDetectionPipeline()
    with pytest.raises(ValueError, match="non-empty"):
        pipeline.process(np.empty((0, 0, 3), dtype=np.uint8), OtsuThreshold())


def test_bundled_sample_scratch_asset() -> None:
    asset_path = Path(__file__).resolve().parents[1] / "assets" / "sample_scratch.jpg"
    raw = cv2.imread(str(asset_path), cv2.IMREAD_COLOR)
    assert raw is not None

    image = np.asarray(raw, dtype=np.uint8)
    pipeline = DefectDetectionPipeline(
        blur_kernel=5,
        morph_kernel_size=3,
        min_defect_area=5.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )
    otsu_res = pipeline.process(image, OtsuThreshold())
    assert otsu_res.contours_found >= 1
    assert 0.1 < otsu_res.defect_percentage < 20.0
