from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.anomaly import FloatArray, MahalanobisPatchStrategy, OnnxAnomalyStrategy
from src.samples import create_synthetic_benchmark_samples
from src.vision import DefectDetectionPipeline, DefectPolarity


@dataclass(frozen=True)
class _FakeNodeArg:
    name: str
    shape: Sequence[int | str | None]


class _FakeAnomalyMapSession:
    """In-memory ONNX session stub returning high anomaly probability on bright regions."""

    def get_inputs(self) -> Sequence[_FakeNodeArg]:
        return [_FakeNodeArg(name="input", shape=[1, 3, 64, 64])]

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, FloatArray],
    ) -> Sequence[FloatArray]:
        _ = output_names
        tensor = input_feed["input"]
        # Return mean channel intensity as anomaly probability map (1, 1, H, W)
        score = np.mean(tensor, axis=1, keepdims=True).astype(np.float32)
        return [score]


class _FakeAutoencoderSession:
    """In-memory ONNX autoencoder stub reconstructing smooth background without sharp defects."""

    def get_inputs(self) -> Sequence[_FakeNodeArg]:
        return [_FakeNodeArg(name="x", shape=[1, 1, 64, 64])]

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, FloatArray],
    ) -> Sequence[FloatArray]:
        _ = output_names
        tensor = input_feed["x"]
        plane = tensor[0, 0]
        smooth = np.asarray(cv2.GaussianBlur(plane, (21, 21), sigmaX=7.0), dtype=np.float32)
        return [smooth[np.newaxis, np.newaxis, :, :]]


def test_mahalanobis_patch_strategy_detects_scratches_and_clears_uniform() -> None:
    samples = create_synthetic_benchmark_samples()
    defective_sample = next(s for s in samples if s.key == "steel_scratches_gt")
    clean_sample = next(s for s in samples if s.key == "clean_reference")

    strategy = MahalanobisPatchStrategy(patch_size=7, z_threshold=4.0)
    pipeline = DefectDetectionPipeline(
        blur_kernel=3,
        morph_kernel_size=3,
        min_defect_area=8.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )

    defect_res = pipeline.process(defective_sample.image, strategy)
    assert defect_res.contours_found >= 1
    assert defect_res.anomaly_heatmap is not None
    assert defect_res.anomaly_heatmap.shape == defective_sample.image.shape

    clean_res = pipeline.process(clean_sample.image, strategy)
    assert clean_res.defect_percentage < 0.2

    uniform = np.full((80, 80, 3), 120, dtype=np.uint8)
    uniform_res = pipeline.process(uniform, strategy)
    assert uniform_res.contours_found == 0
    assert uniform_res.defect_percentage == 0.0


def test_onnx_anomaly_strategy_score_map_and_autoencoder_modes() -> None:
    img = np.full((100, 100, 3), 30, dtype=np.uint8)
    img[40:55, 30:70] = 240

    pipeline = DefectDetectionPipeline(
        blur_kernel=1,
        morph_kernel_size=1,
        min_defect_area=10.0,
        polarity=DefectPolarity.BRIGHT_ON_DARK,
    )

    map_strategy = OnnxAnomalyStrategy(
        input_size=(64, 64),
        score_threshold=0.5,
        output_mode="anomaly_map",
        session=_FakeAnomalyMapSession(),
    )
    map_res = pipeline.process(img, map_strategy)
    assert map_res.contours_found == 1
    assert map_res.anomaly_heatmap is not None
    assert 4.0 <= map_res.defect_percentage <= 8.0

    ae_strategy = OnnxAnomalyStrategy(
        input_size=(64, 64),
        score_threshold=0.25,
        output_mode="reconstruction",
        session=_FakeAutoencoderSession(),
    )
    ae_res = pipeline.process(img, ae_strategy)
    assert ae_res.contours_found == 1
    assert ae_res.anomaly_heatmap is not None


def test_onnx_and_mahalanobis_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="patch_size"):
        MahalanobisPatchStrategy(patch_size=1)

    with pytest.raises(ValueError, match="score_threshold"):
        OnnxAnomalyStrategy(score_threshold=1.5, session=_FakeAnomalyMapSession())

    with pytest.raises(FileNotFoundError):
        OnnxAnomalyStrategy(model_path=tmp_path / "missing_model.onnx")

    with pytest.raises(ValueError, match="Either"):
        OnnxAnomalyStrategy()
