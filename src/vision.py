from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
import numpy.typing as npt

GrayImage = npt.NDArray[np.uint8]
ColorImage = npt.NDArray[np.uint8]
HistogramArray = npt.NDArray[np.float32]


class DefectPolarity(str, Enum):
    """Defines whether surface defects appear brighter, darker, or both relative to background."""

    BRIGHT_ON_DARK = "bright_on_dark"
    DARK_ON_LIGHT = "dark_on_light"
    BOTH = "both"


class DefectClass(str, Enum):
    """Geometric category assigned to each detected connected anomaly region."""

    SCRATCH = "Scratch"
    PIT_DENT = "Pit / Dent"
    IRREGULAR = "Irregular"


# BGR palette for per-class overlay visualization
DEFECT_CLASS_COLORS_BGR: dict[DefectClass, tuple[int, int, int]] = {
    DefectClass.SCRATCH: (0, 69, 255),  # Orange-Red
    DefectClass.PIT_DENT: (255, 191, 0),  # Cyan-Blue
    DefectClass.IRREGULAR: (180, 0, 255),  # Magenta
}


@dataclass(frozen=True, slots=True)
class DefectRegion:
    """Geometric and photometric descriptor for a single detected surface anomaly."""

    defect_id: int
    defect_type: DefectClass
    area_px: int
    area_mm2: float | None
    bbox: tuple[int, int, int, int]
    aspect_ratio: float
    circularity: float
    solidity: float
    mean_intensity: float


@dataclass(frozen=True, slots=True)
class InspectionResult:
    """Immutable result container produced by DefectDetectionPipeline."""

    result_image: ColorImage
    threshold_mask: GrayImage
    defect_percentage: float
    histogram: HistogramArray
    applied_threshold: float | None
    contours_found: int
    preprocessed_image: GrayImage | None = None
    anomaly_heatmap: ColorImage | None = None
    regions: tuple[DefectRegion, ...] = ()
    total_defect_area_mm2: float | None = None


@dataclass(frozen=True, slots=True)
class QualityVerdict:
    """Outcome of evaluating an InspectionResult against a QualityGate specification."""

    passed: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QualityGate:
    """Configurable industrial acceptance tolerances for PASS / FAIL inspection."""

    max_defect_percentage: float = 1.0
    max_single_defect_area: float | None = None
    max_defect_count: int | None = None
    area_in_mm2: bool = False

    def evaluate(self, result: InspectionResult) -> QualityVerdict:
        failures: list[str] = []

        if result.defect_percentage > self.max_defect_percentage:
            failures.append(
                f"Defect area {result.defect_percentage:.2f}% > "
                f"limit {self.max_defect_percentage:.2f}%"
            )

        if self.max_defect_count is not None and result.contours_found > self.max_defect_count:
            failures.append(
                f"Anomaly count {result.contours_found} > limit {self.max_defect_count}"
            )

        if self.max_single_defect_area is not None and result.regions:
            if self.area_in_mm2:
                mm2_values = [r.area_mm2 for r in result.regions if r.area_mm2 is not None]
                if mm2_values:
                    largest_mm2 = max(mm2_values)
                    if largest_mm2 > self.max_single_defect_area:
                        failures.append(
                            f"Max single defect {largest_mm2:.3f} mm² > "
                            f"limit {self.max_single_defect_area:.3f} mm²"
                        )
            else:
                largest_px = max(r.area_px for r in result.regions)
                if float(largest_px) > self.max_single_defect_area:
                    failures.append(
                        f"Max single defect {largest_px} px > "
                        f"limit {self.max_single_defect_area:.1f} px"
                    )

        return QualityVerdict(passed=len(failures) == 0, reasons=tuple(failures))


def classify_defect_geometry(
    aspect_ratio: float,
    circularity: float,
    solidity: float,
) -> DefectClass:
    """Heuristically classifies a defect region from scale-invariant shape descriptors."""
    if aspect_ratio >= 3.0 or (aspect_ratio >= 2.2 and circularity < 0.35):
        return DefectClass.SCRATCH
    if circularity >= 0.45 and solidity >= 0.75 and aspect_ratio < 2.2:
        return DefectClass.PIT_DENT
    return DefectClass.IRREGULAR


def regions_to_records(
    regions: Sequence[DefectRegion],
) -> list[dict[str, int | float | str | None]]:
    """Serializes DefectRegion objects into flat dictionaries for DataFrame / CSV / JSON export."""
    records: list[dict[str, int | float | str | None]] = []
    for reg in regions:
        x, y, w, h = reg.bbox
        records.append(
            {
                "id": reg.defect_id,
                "class": reg.defect_type.value,
                "area_px": reg.area_px,
                "area_mm2": round(reg.area_mm2, 4) if reg.area_mm2 is not None else None,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "aspect_ratio": round(reg.aspect_ratio, 2),
                "circularity": round(reg.circularity, 3),
                "solidity": round(reg.solidity, 3),
                "mean_intensity": round(reg.mean_intensity, 1),
            }
        )
    return records


class SegmentationStrategy(ABC):
    """Abstract base class for classical and ML segmentation strategies (Strategy Pattern)."""

    @abstractmethod
    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        """Binarizes a single-channel grayscale image into a foreground defect mask."""

    def segment(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None, GrayImage | None]:
        """Returns (binary_mask, applied_threshold, optional_anomaly_score_map_uint8)."""
        mask, applied = self.apply(image, polarity=polarity)
        return mask, applied, None


# Backward-compatible alias
ThresholdStrategy = SegmentationStrategy


def _deviation_from_median(image: GrayImage) -> GrayImage:
    """Computes |I - median(I)| so both bright and dark anomalies become positive peaks."""
    median_val = int(np.median(image))
    median_img = np.full_like(image, median_val)
    return np.asarray(cv2.absdiff(image, median_img), dtype=np.uint8)


class OtsuThreshold(SegmentationStrategy):
    """Global statistical thresholding minimizing intra-class variance."""

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        target = _deviation_from_median(image) if polarity == DefectPolarity.BOTH else image
        min_val = int(np.min(target))
        max_val = int(np.max(target))
        if min_val == max_val:
            return np.zeros_like(image), float(min_val)

        thresh_flag = (
            cv2.THRESH_BINARY_INV if polarity == DefectPolarity.DARK_ON_LIGHT else cv2.THRESH_BINARY
        )
        val, mask = cv2.threshold(target, 0, 255, thresh_flag + cv2.THRESH_OTSU)
        return np.asarray(mask, dtype=np.uint8), float(val)


class AdaptiveThreshold(SegmentationStrategy):
    """Local Gaussian neighborhood thresholding for uneven illumination."""

    def __init__(self, block_size: int = 11, c_constant: int = 5) -> None:
        if block_size < 3:
            raise ValueError(f"block_size must be >= 3, got {block_size}.")
        self.block_size = block_size if block_size % 2 != 0 else block_size + 1
        self.c_constant = c_constant

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        if polarity == DefectPolarity.BOTH:
            bright_mask, _ = self.apply(image, polarity=DefectPolarity.BRIGHT_ON_DARK)
            dark_mask, _ = self.apply(image, polarity=DefectPolarity.DARK_ON_LIGHT)
            return np.asarray(cv2.bitwise_or(bright_mask, dark_mask), dtype=np.uint8), None

        if polarity == DefectPolarity.BRIGHT_ON_DARK:
            thresh_flag = cv2.THRESH_BINARY
            effective_c = -self.c_constant
        else:
            thresh_flag = cv2.THRESH_BINARY_INV
            effective_c = self.c_constant

        mask = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_flag,
            self.block_size,
            effective_c,
        )
        return np.asarray(mask, dtype=np.uint8), None


class ManualThreshold(SegmentationStrategy):
    """Global fixed-value thresholding."""

    def __init__(self, threshold_value: int = 150) -> None:
        if not 0 <= threshold_value <= 255:
            raise ValueError(f"threshold_value must be in [0, 255], got {threshold_value}.")
        self.threshold_value = threshold_value

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        target = _deviation_from_median(image) if polarity == DefectPolarity.BOTH else image
        thresh_flag = (
            cv2.THRESH_BINARY_INV if polarity == DefectPolarity.DARK_ON_LIGHT else cv2.THRESH_BINARY
        )
        _, mask = cv2.threshold(target, self.threshold_value, 255, thresh_flag)
        return np.asarray(mask, dtype=np.uint8), float(self.threshold_value)


class CannyEdgeStrategy(SegmentationStrategy):
    """Gradient-based Canny edge detector with morphological stroke bridging for fine cracks."""

    def __init__(
        self,
        low_threshold: int = 50,
        high_threshold: int = 150,
        dilate_iterations: int = 1,
    ) -> None:
        if low_threshold < 0 or high_threshold <= low_threshold:
            raise ValueError(
                f"Expected 0 <= low_threshold < high_threshold, got "
                f"({low_threshold}, {high_threshold})."
            )
        if dilate_iterations < 0:
            raise ValueError(f"dilate_iterations must be >= 0, got {dilate_iterations}.")
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.dilate_iterations = dilate_iterations

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        edges = np.asarray(
            cv2.Canny(image, self.low_threshold, self.high_threshold),
            dtype=np.uint8,
        )
        if int(cv2.countNonZero(edges)) == 0:
            return edges, float(self.high_threshold)

        kernel = np.ones((3, 3), dtype=np.uint8)
        if polarity != DefectPolarity.BOTH:
            bg = float(np.median(image))
            local_max = cv2.dilate(image, kernel).astype(np.float32)
            local_min = cv2.erode(image, kernel).astype(np.float32)
            bright_contrast = local_max - bg
            dark_contrast = bg - local_min
            if polarity == DefectPolarity.BRIGHT_ON_DARK:
                edges = np.where(bright_contrast >= dark_contrast, edges, np.uint8(0))
            else:
                edges = np.where(dark_contrast >= bright_contrast, edges, np.uint8(0))

        if self.dilate_iterations > 0 and int(cv2.countNonZero(edges)) > 0:
            edges = np.asarray(
                cv2.dilate(edges, kernel, iterations=self.dilate_iterations),
                dtype=np.uint8,
            )

        return np.asarray(edges, dtype=np.uint8), float(self.high_threshold)


class DifferenceOfGaussiansStrategy(SegmentationStrategy):
    """Spatial bandpass filter isolating local texture defects from illumination gradients."""

    def __init__(
        self,
        sigma_small: float = 1.0,
        sigma_large: float = 4.0,
        threshold_value: int = 12,
    ) -> None:
        if sigma_small <= 0.0 or sigma_large <= sigma_small:
            raise ValueError(
                f"Expected 0 < sigma_small < sigma_large, got ({sigma_small}, {sigma_large})."
            )
        if not 1 <= threshold_value <= 255:
            raise ValueError(f"threshold_value must be in [1, 255], got {threshold_value}.")
        self.sigma_small = sigma_small
        self.sigma_large = sigma_large
        self.threshold_value = threshold_value

    def segment(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None, GrayImage | None]:
        img_f = image.astype(np.float32)
        g_small = cv2.GaussianBlur(img_f, (0, 0), sigmaX=self.sigma_small)
        g_large = cv2.GaussianBlur(img_f, (0, 0), sigmaX=self.sigma_large)

        if polarity == DefectPolarity.BRIGHT_ON_DARK:
            bandpass = np.clip(g_small - g_large, 0.0, 255.0)
        elif polarity == DefectPolarity.DARK_ON_LIGHT:
            bandpass = np.clip(g_large - g_small, 0.0, 255.0)
        else:
            bandpass = np.clip(np.abs(g_small - g_large), 0.0, 255.0)

        score_map: GrayImage = np.round(bandpass).astype(np.uint8)
        _, mask = cv2.threshold(score_map, self.threshold_value, 255, cv2.THRESH_BINARY)
        return np.asarray(mask, dtype=np.uint8), float(self.threshold_value), score_map

    def apply(
        self,
        image: GrayImage,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
    ) -> tuple[GrayImage, float | None]:
        mask, thresh, _ = self.segment(image, polarity=polarity)
        return mask, thresh


class DefectDetectionPipeline:
    """
    Object-Oriented Pipeline for industrial surface defect detection.

    Supports illumination normalization (CLAHE, Top-Hat/Black-Hat), interchangeable
    classical/ML segmentation strategies, morphological cleaning, connected-component
    filtering, and per-defect geometric classification.
    """

    def __init__(
        self,
        blur_kernel: int = 5,
        morph_kernel_size: int = 3,
        min_defect_area: float = 2.0,
        polarity: DefectPolarity = DefectPolarity.BRIGHT_ON_DARK,
        use_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: int = 8,
        use_tophat: bool = False,
        tophat_kernel_size: int = 15,
        mm_per_pixel: float | None = None,
    ) -> None:
        if blur_kernel < 1:
            raise ValueError(f"blur_kernel must be >= 1, got {blur_kernel}.")
        if morph_kernel_size < 1:
            raise ValueError(f"morph_kernel_size must be >= 1, got {morph_kernel_size}.")
        if min_defect_area < 0.0:
            raise ValueError(f"min_defect_area must be >= 0.0, got {min_defect_area}.")
        if clahe_clip_limit <= 0.0:
            raise ValueError(f"clahe_clip_limit must be > 0.0, got {clahe_clip_limit}.")
        if clahe_tile_size < 2:
            raise ValueError(f"clahe_tile_size must be >= 2, got {clahe_tile_size}.")
        if tophat_kernel_size < 3:
            raise ValueError(f"tophat_kernel_size must be >= 3, got {tophat_kernel_size}.")
        if mm_per_pixel is not None and mm_per_pixel <= 0.0:
            raise ValueError(f"mm_per_pixel must be > 0.0 when set, got {mm_per_pixel}.")

        self.blur_kernel = blur_kernel if blur_kernel % 2 != 0 else blur_kernel + 1
        effective_morph = morph_kernel_size if morph_kernel_size % 2 != 0 else morph_kernel_size + 1
        self.morph_kernel_size = effective_morph
        self.morph_kernel: GrayImage = np.ones((effective_morph, effective_morph), dtype=np.uint8)
        self.min_defect_area = min_defect_area
        self.polarity = polarity

        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size

        self.use_tophat = use_tophat
        self.tophat_kernel_size = (
            tophat_kernel_size if tophat_kernel_size % 2 != 0 else tophat_kernel_size + 1
        )
        self.mm_per_pixel = mm_per_pixel

    @staticmethod
    def _normalize_input(image: npt.NDArray[np.uint8]) -> tuple[ColorImage, GrayImage]:
        """Validates input array and returns a 3-channel BGR copy and 1-channel grayscale view."""
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty numpy ndarray.")
        if image.dtype != np.uint8:
            raise ValueError(f"Input image must have dtype uint8, got {image.dtype}.")

        if image.ndim == 2:
            gray = image
            bgr = np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
            return bgr, gray

        if image.ndim == 3 and image.shape[2] == 3:
            bgr = image.copy()
            gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
            return bgr, gray

        if image.ndim == 3 and image.shape[2] == 4:
            bgr = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
            gray = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
            return bgr, gray

        raise ValueError(f"Unsupported image shape {image.shape}; expected (H, W) or (H, W, 3/4).")

    def _preprocess(self, gray: GrayImage) -> GrayImage:
        """Applies optional CLAHE, Gaussian denoising, and Top-Hat/Black-Hat background removal."""
        work = gray
        if self.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=(self.clahe_tile_size, self.clahe_tile_size),
            )
            work = np.asarray(clahe.apply(work), dtype=np.uint8)

        if self.blur_kernel > 1:
            work = np.asarray(
                cv2.GaussianBlur(work, (self.blur_kernel, self.blur_kernel), 0),
                dtype=np.uint8,
            )
        else:
            work = work.copy()

        if self.use_tophat:
            se = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.tophat_kernel_size, self.tophat_kernel_size),
            )
            if self.polarity == DefectPolarity.BRIGHT_ON_DARK:
                work = np.asarray(cv2.morphologyEx(work, cv2.MORPH_TOPHAT, se), dtype=np.uint8)
            elif self.polarity == DefectPolarity.DARK_ON_LIGHT:
                work = np.asarray(cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, se), dtype=np.uint8)
            else:
                top = cv2.morphologyEx(work, cv2.MORPH_TOPHAT, se)
                black = cv2.morphologyEx(work, cv2.MORPH_BLACKHAT, se)
                work = np.asarray(cv2.max(top, black), dtype=np.uint8)

        return work

    def _extract_and_draw_regions(
        self,
        labels: npt.NDArray[np.int32],
        stats: npt.NDArray[np.int32],
        valid_labels: list[int],
        gray: GrayImage,
        canvas: ColorImage,
    ) -> list[DefectRegion]:
        """Extracts shape descriptors per component and draws class-colored contours."""
        mm2_scale = (self.mm_per_pixel * self.mm_per_pixel) if self.mm_per_pixel else None
        regions: list[DefectRegion] = []

        for idx, lbl in enumerate(valid_labels, start=1):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])

            roi_labels = labels[y : y + h, x : x + w]
            roi_mask: GrayImage = np.where(roi_labels == lbl, np.uint8(255), np.uint8(0))
            roi_gray = gray[y : y + h, x : x + w]
            mean_intensity = float(roi_gray[roi_labels == lbl].mean())

            contours, _ = cv2.findContours(roi_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue

            primary_cnt = max(contours, key=lambda c: c.shape[0])
            (_, (rw, rh), _) = cv2.minAreaRect(primary_cnt)
            major_axis = max(float(rw), float(rh)) + 1.0
            minor_axis = min(float(rw), float(rh)) + 1.0
            aspect_ratio = major_axis / minor_axis

            hull = cv2.convexHull(primary_cnt)
            roi_hull = np.zeros_like(roi_mask)
            cv2.fillConvexPoly(roi_hull, hull, 255)
            hull_px = max(int(cv2.countNonZero(roi_hull)), area_px)
            solidity = float(area_px) / float(hull_px)

            perimeter = max(float(cv2.arcLength(primary_cnt, True)), 4.0)
            circularity = float(min(1.0, (4.0 * np.pi * float(area_px)) / (perimeter * perimeter)))

            defect_type = classify_defect_geometry(
                aspect_ratio=aspect_ratio,
                circularity=circularity,
                solidity=solidity,
            )
            color = DEFECT_CLASS_COLORS_BGR[defect_type]

            shifted_contours = [cnt + np.array([[[x, y]]], dtype=cnt.dtype) for cnt in contours]
            cv2.drawContours(canvas, shifted_contours, -1, color, 2)

            area_mm2 = (float(area_px) * mm2_scale) if mm2_scale is not None else None
            regions.append(
                DefectRegion(
                    defect_id=idx,
                    defect_type=defect_type,
                    area_px=area_px,
                    area_mm2=area_mm2,
                    bbox=(x, y, w, h),
                    aspect_ratio=aspect_ratio,
                    circularity=circularity,
                    solidity=solidity,
                    mean_intensity=mean_intensity,
                )
            )

        return regions

    def process(
        self,
        image: npt.NDArray[np.uint8],
        strategy: SegmentationStrategy,
    ) -> InspectionResult:
        """
        Executes the full vision pipeline on an input image.

        Args:
            image: Input surface image (Grayscale, BGR, or BGRA uint8 array).
            strategy: The segmentation strategy to employ.

        Returns:
            InspectionResult with annotated BGR image, filtered mask, regions, and metrics.
        """
        result_image, gray = self._normalize_input(image)

        # 1. Illumination Normalization & Denoising
        preprocessed = self._preprocess(gray)

        # Top-Hat / Black-Hat rectifies anomalies of any polarity into bright peaks on dark base
        effective_polarity = DefectPolarity.BRIGHT_ON_DARK if self.use_tophat else self.polarity

        # 2. Segmentation (Classical or ML Anomaly Strategy)
        threshold_mask, applied_thresh, score_map = strategy.segment(
            preprocessed,
            polarity=effective_polarity,
        )

        anomaly_heatmap: ColorImage | None = None
        if score_map is not None:
            anomaly_heatmap = np.asarray(
                cv2.applyColorMap(score_map, cv2.COLORMAP_INFERNO),
                dtype=np.uint8,
            )

        # 3. Morphological Cleaning (Opening removes isolated noise; Closing bridges small gaps)
        if self.morph_kernel_size > 1:
            clean_mask = np.asarray(
                cv2.morphologyEx(threshold_mask, cv2.MORPH_OPEN, self.morph_kernel),
                dtype=np.uint8,
            )
            clean_mask = np.asarray(
                cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.morph_kernel),
                dtype=np.uint8,
            )
        else:
            clean_mask = threshold_mask

        # 4. Connected-Component Pixel-Area Filtering & Per-Defect Geometry
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            clean_mask,
            connectivity=8,
        )
        valid_labels = [
            lbl
            for lbl in range(1, num_labels)
            if float(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_defect_area
        ]

        keep_lut = np.zeros(num_labels, dtype=np.uint8)
        if valid_labels:
            keep_lut[valid_labels] = 255
        filtered_mask: GrayImage = keep_lut[labels]

        regions = self._extract_and_draw_regions(
            labels=np.asarray(labels, dtype=np.int32),
            stats=np.asarray(stats, dtype=np.int32),
            valid_labels=valid_labels,
            gray=gray,
            canvas=result_image,
        )

        # 5. Metrics & Intensity Histogram (computed strictly from filtered_mask)
        total_pixels = gray.shape[0] * gray.shape[1]
        defect_pixels = int(cv2.countNonZero(filtered_mask))
        defect_percentage = (defect_pixels / total_pixels) * 100.0
        total_mm2 = (
            float(defect_pixels) * self.mm_per_pixel * self.mm_per_pixel
            if self.mm_per_pixel is not None
            else None
        )
        hist: HistogramArray = np.asarray(
            cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten(),
            dtype=np.float32,
        )

        return InspectionResult(
            result_image=result_image,
            threshold_mask=filtered_mask,
            defect_percentage=defect_percentage,
            histogram=hist,
            applied_threshold=applied_thresh,
            contours_found=len(regions),
            preprocessed_image=preprocessed,
            anomaly_heatmap=anomaly_heatmap,
            regions=tuple(regions),
            total_defect_area_mm2=total_mm2,
        )
