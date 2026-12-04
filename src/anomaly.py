from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from src.vision import DefectPolarity, GrayImage, SegmentationStrategy

FloatArray = npt.NDArray[np.float32]


class OnnxNodeArgProtocol(Protocol):
    """Minimal typing protocol for onnxruntime NodeArg metadata."""

    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[int | str | None]: ...


class OnnxSessionProtocol(Protocol):
    """Minimal typing protocol for onnxruntime.InferenceSession."""

    def get_inputs(self) -> Sequence[OnnxNodeArgProtocol]: ...

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, FloatArray],
    ) -> Sequence[FloatArray]: ...


class MahalanobisPatchStrategy(SegmentationStrategy):
    """
    Unsupervised multi-scale patch anomaly detector inspired by PaDiM.

    Models normal surface appearance across 4 local spatial-texture channels
    (illumination-leveled intensity, Sobel gradient magnitude, Laplacian response,
    and local patch standard deviation) with a robust multivariate Gaussian and
    scores each pixel by its Mahalanobis distance.
    """

    def __init__(
        self,
        patch_size: int = 7,
        z_threshold: float = 3.5,
        regularization: float = 1e-2,
    ) -> None:
        if patch_size < 3:
            raise ValueError(f"patch_size must be >= 3, got {patch_size}.")
        if z_threshold <= 0.0:
            raise ValueError(f"z_threshold must be > 0.0, got {z_threshold}.")
        if regularization <= 0.0:
            raise ValueError(f"regularization must be > 0.0, got {regularization}.")

        self.patch_size = patch_size if patch_size % 2 != 0 else patch_size + 1
        self.z_threshold = z_threshold
        self.regularization = regularization

    def _extract_feature_cube(self, image: GrayImage) -> tuple[FloatArray, FloatArray]:
        """Extracts (H, W, 4) float32 local texture features and signed background residual."""
        img_f = image.astype(np.float32)

        bg_sigma = max(float(self.patch_size), 5.0)
        local_bg = np.asarray(cv2.GaussianBlur(img_f, (0, 0), sigmaX=bg_sigma), dtype=np.float32)
        signed_residual = img_f - local_bg
        abs_residual = np.abs(signed_residual)

        gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.asarray(cv2.magnitude(gx, gy), dtype=np.float32)

        lap = np.abs(np.asarray(cv2.Laplacian(img_f, cv2.CV_32F, ksize=3), dtype=np.float32))

        ksize = (self.patch_size, self.patch_size)
        local_mean = cv2.blur(img_f, ksize)
        local_sq_mean = cv2.blur(img_f * img_f, ksize)
        local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
        local_std = np.sqrt(local_var, dtype=np.float32)

        features = np.stack([abs_residual, grad_mag, lap, local_std], axis=-1)
        return features, signed_residual

    def segment(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None, GrayImage | None]:
        if int(np.min(image)) == int(np.max(image)):
            zeros = np.zeros_like(image)
            return zeros, self.z_threshold, zeros

        h, w = image.shape
        features, signed_residual = self._extract_feature_cube(image)
        flat = features.reshape(-1, 4)

        # Robust background fit: estimate center via median and fit covariance on the
        # core 85% inlier pixels so large defects do not inflate background variance.
        center = np.median(flat, axis=0)
        centered = flat - center
        l1_norm = np.sum(np.abs(centered), axis=1)
        cutoff = float(np.percentile(l1_norm, 85.0))
        inliers = centered[l1_norm <= cutoff]
        if inliers.shape[0] < 16:
            inliers = centered

        cov = (inliers.T @ inliers) / float(max(inliers.shape[0] - 1, 1))
        # Ensure minimum noise floor of 1.0 gray-level variance so near-flat clean
        # surfaces do not amplify quantization noise into false positives.
        reg_diag = np.maximum(np.diag(cov) * self.regularization, 1.0)
        cov_reg = cov + np.diag(reg_diag)
        inv_cov = np.linalg.inv(cov_reg).astype(np.float32)

        quad = np.einsum("ni,ij,nj->n", centered, inv_cov, centered, optimize=True)
        dist = np.sqrt(np.maximum(quad, 0.0), dtype=np.float32).reshape(h, w)

        if polarity == DefectPolarity.BRIGHT_ON_DARK:
            dist = np.where(signed_residual >= 0.0, dist, np.float32(0.0))
        elif polarity == DefectPolarity.DARK_ON_LIGHT:
            dist = np.where(signed_residual <= 0.0, dist, np.float32(0.0))

        # Map z_threshold -> 128 and 2 * z_threshold -> 255 for calibrated heatmap display
        scaled = np.clip((dist / (2.0 * self.z_threshold)) * 255.0, 0.0, 255.0)
        score_map: GrayImage = np.round(scaled).astype(np.uint8)
        mask: GrayImage = np.where(dist >= self.z_threshold, np.uint8(255), np.uint8(0))

        return mask, float(self.z_threshold), score_map

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        mask, thresh, _ = self.segment(image, polarity=polarity)
        return mask, thresh


class OnnxAnomalyStrategy(SegmentationStrategy):
    """
    Hybrid ML segmentation strategy running an exported ONNX anomaly model.

    Supports both direct pixel-score models (e.g. anomalib PatchCore / PaDiM / UNet
    returning an anomaly map) and convolutional autoencoders (`output_mode='reconstruction'`).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        input_size: tuple[int, int] = (256, 256),
        score_threshold: float = 0.5,
        output_mode: Literal["anomaly_map", "reconstruction"] = "anomaly_map",
        session: OnnxSessionProtocol | None = None,
    ) -> None:
        if input_size[0] < 8 or input_size[1] < 8:
            raise ValueError(f"input_size dimensions must be >= 8, got {input_size}.")
        if not 0.0 < score_threshold < 1.0:
            raise ValueError(f"score_threshold must be in (0.0, 1.0), got {score_threshold}.")

        self.input_size = input_size
        self.score_threshold = score_threshold
        self.output_mode = output_mode
        self._session: OnnxSessionProtocol

        if session is not None:
            self._session = session
        elif model_path is not None:
            resolved = Path(model_path)
            if not resolved.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {resolved}")
            try:
                ort = importlib.import_module("onnxruntime")
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "onnxruntime is required for OnnxAnomalyStrategy. "
                    'Install it with: pip install -e ".[ml]"'
                ) from exc
            created_session: OnnxSessionProtocol = ort.InferenceSession(
                str(resolved),
                providers=["CPUExecutionProvider"],
            )
            self._session = created_session
        else:
            raise ValueError("Either 'model_path' or 'session' must be provided.")

    def _prepare_tensor(self, image: GrayImage, channels: int) -> FloatArray:
        target_w, target_h = self.input_size
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        norm = resized.astype(np.float32) / np.float32(255.0)
        if channels == 1:
            return np.asarray(norm[np.newaxis, np.newaxis, :, :], dtype=np.float32)
        rgb = np.stack([norm, norm, norm], axis=0)
        return np.asarray(rgb[np.newaxis, :, :, :], dtype=np.float32)

    def segment(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None, GrayImage | None]:
        orig_h, orig_w = image.shape
        input_meta = self._session.get_inputs()[0]
        shape = input_meta.shape
        channels = 1 if (len(shape) >= 2 and shape[1] == 1) else 3

        input_tensor = self._prepare_tensor(image, channels=channels)
        outputs = self._session.run(None, {input_meta.name: input_tensor})
        raw_out = np.asarray(outputs[0], dtype=np.float32)

        if self.output_mode == "reconstruction":
            diff = input_tensor - raw_out
            if polarity == DefectPolarity.BRIGHT_ON_DARK:
                err_map = np.mean(np.maximum(diff, 0.0), axis=1)[0]
            elif polarity == DefectPolarity.DARK_ON_LIGHT:
                err_map = np.mean(np.maximum(-diff, 0.0), axis=1)[0]
            else:
                err_map = np.mean(np.abs(diff), axis=1)[0]
            raw_map = err_map
        else:
            squeezed = np.squeeze(raw_out)
            if squeezed.ndim == 3:
                raw_map = np.mean(squeezed, axis=0)
            elif squeezed.ndim == 2:
                raw_map = squeezed
            else:
                raise ValueError(f"Unsupported ONNX output tensor shape {raw_out.shape}.")

        resized_map = np.asarray(
            cv2.resize(raw_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        clipped = np.clip(resized_map, 0.0, 1.0)
        score_map: GrayImage = np.round(clipped * 255.0).astype(np.uint8)
        thresh_u8 = round(self.score_threshold * 255.0)
        mask: GrayImage = np.where(clipped >= self.score_threshold, np.uint8(255), np.uint8(0))

        return mask, float(thresh_u8), score_map

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        mask, thresh, _ = self.segment(image, polarity=polarity)
        return mask, thresh
