<div align="center">

# 🔍 Industrial Surface Defect Detection

**Real-Time Metallic Surface Inspection · Unsupervised Anomaly Detection · Quantitative QC Analytics**

[![CI](https://github.com/Steph-The-Dev/surface-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Steph-The-Dev/surface-defect-detection/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Typechecked: mypy strict](https://img.shields.io/badge/mypy-strict-2A6DB2)](https://mypy-lang.org/)
[![Built with Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

[Key Capabilities](#-key-capabilities) •
[Architecture](#-pipeline-architecture) •
[Segmentation Strategies](#-segmentation-strategies) •
[Dashboard Suite](#-interactive-dashboard-suite) •
[Quickstart](#-quickstart) •
[CLI Benchmarking](#-quantitative-benchmarking)

</div>

---

> **Origin:** Rooted in a background in **color grading** — where reading histograms, normalizing uneven illumination, and separating subtle visual signal from sensor noise is daily craft — applied here to industrial surface quality inspection with a clean, strictly typed architecture bridging classical CV and unsupervised ML.

## ✨ Key Capabilities

| Pillar | What's Inside |
| :--- | :--- |
| **🛡️ Illumination Normalization** | Optional **CLAHE** contrast equalization and **Morphological Top-Hat / Black-Hat** background subtraction remove specular glare and lighting gradients on brushed steel. |
| **🌓 7 Interchangeable Strategies** | Unified `SegmentationStrategy` interface spanning global/local thresholding, Canny/DoG filters, **PaDiM-inspired Mahalanobis patch modeling**, and **ONNX Runtime** inference. |
| **📐 Per-Defect Geometry & Classes** | Connected-component analysis (accurate down to **1px hairline scratches**) extracts area (`px` & calibrated `mm²`), `minAreaRect` aspect ratio, circularity, and hull solidity to classify **Scratch**, **Pit / Dent**, and **Irregular** defects. |
| **🚦 Configurable Quality Gate** | Industrial PASS/FAIL verdicts driven by max defect area `%`, max single-defect size (`px` / `mm²`), and max anomaly count — with downloadable **CSV & JSON** inspection reports. |
| **🔬 Ground-Truth Benchmarking** | Pixel-level **IoU, Dice (F1), Precision, Recall, and Specificity** evaluation in both an interactive dashboard tab and a standalone CLI (`python -m src.evaluate`). |

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A["Input Surface (Gray / BGR / BGRA)"] --> B["Illumination Prep (CLAHE + Blur + Top-Hat / Black-Hat)"]
    B --> C["SegmentationStrategy (Classical CV / Mahalanobis / ONNX)"]
    C --> D["Morphological Clean (Opening + Closing)"]
    D --> E["8-Connected Components & Area Filter"]
    E --> F["Shape Descriptors & Defect Classifier"]
    F --> G["QualityGate Verdict, Heatmaps & QC Exports"]
```

### Repository Layout

```text
surface-defect-detection/
├── .github/workflows/
│   └── ci.yml              # Automated Ruff, Mypy (strict), and Pytest matrix
├── .streamlit/
│   └── config.toml         # Light/Dark industrial theme & Cloud upload limits
├── assets/
│   ├── masks/              # Pixel-accurate binary ground-truth masks
│   ├── samples/            # Synthetic industrial benchmark surfaces
│   └── sample_scratch.jpg  # Reference metallic scratch image
├── src/
│   ├── __init__.py         # Public package API
│   ├── vision.py           # Pipeline, preprocessing, CV strategies, geometry & QualityGate
│   ├── anomaly.py          # MahalanobisPatchStrategy (PaDiM-lite) & OnnxAnomalyStrategy
│   ├── evaluate.py         # Pixel-level IoU / Dice / Precision / Recall engine & CLI
│   └── samples.py          # 1-Click gallery & synthetic ground-truth benchmark surfaces
├── tests/                  # Unit, integration & headless Streamlit AppTest suite
├── .python-version         # Pins Python 3.12 for Streamlit Community Cloud wheels
├── app.py                  # Multi-tab Streamlit inspection & benchmarking dashboard
├── streamlit_app.py        # Canonical Streamlit Community Cloud entrypoint
├── Makefile                # Developer automation shortcuts
├── pyproject.toml          # Packaging & strict QA configuration
└── requirements.txt        # Cloud & local runtime dependencies (incl. ONNX Runtime)
```

---

## 🧠 Segmentation Strategies

All algorithms implement `SegmentationStrategy` and support **`BRIGHT_ON_DARK`**, **`DARK_ON_LIGHT`**, and **`BOTH` (dual-polarity)** inspection modes:

| Strategy | Category | Heatmap | Best Suited For |
| :--- | :--- | :---: | :--- |
| `AdaptiveThreshold` | Local Classical | — | Metallic surfaces with smooth lighting variations and reflections |
| `OtsuThreshold` | Global Statistical | — | Uniformly lit surfaces with bimodal foreground/background contrast |
| `ManualThreshold` | Global Fixed | — | Calibrated inline camera rigs with locked exposure |
| `CannyEdgeStrategy` | Gradient / Edge | — | Sharp hairline cracks and fine directional scratches |
| `DifferenceOfGaussiansStrategy` | Spatial Bandpass | ✅ | Isolating mid-frequency surface defects from illumination ramps |
| `MahalanobisPatchStrategy` | Unsupervised ML | ✅ | Zero-shot textured metal inspection via 4-channel multivariate Gaussian $D_M(x)$ |
| `OnnxAnomalyStrategy` | Deep Learning | ✅ | Plug-in `.onnx` inference for PatchCore, PaDiM, U-Net, or Autoencoders |

### Geometric Defect Classification

Each connected component surviving `min_defect_area` is analyzed on its local ROI and color-coded on the inspection overlay:

| Defect Class | Overlay Color | Geometric Criterion |
| :--- | :--- | :--- |
| **Scratch** | 🟧 Orange-Red | `aspect_ratio >= 3.0` or elongated low-circularity filament (`aspect_ratio >= 2.2` & `circularity < 0.35`) |
| **Pit / Dent** | 🟦 Cyan-Blue | Compact convex anomaly (`circularity >= 0.45`, `solidity >= 0.75`, `aspect_ratio < 2.2`) |
| **Irregular** | 🟪 Magenta | Complex spalling, stains, or branching surface inclusions |

---

## 🖥️ Interactive Dashboard Suite

Launching `streamlit run app.py` provides three dedicated workflows:

1. **🔍 Single Surface Inspection**
   - Instant **1-Click Sample Gallery** (bundled steel scratch + synthetic ground-truth surfaces) or custom image upload.
   - Side-by-side stages: *Original Surface* → *Filtered Binary Mask* → *Inferno Anomaly Heatmap* → *Classified Anomalies*.
   - Interactive **Altair Pixel Intensity Histogram** with a live threshold rule, per-region geometry table, and **CSV / JSON** export.
2. **📦 Batch Lot Inspection**
   - Multi-file upload or gallery batch execution computing **First-Pass Yield (%)**, failed part counts, defect class distribution charts, and lot summary CSV export.
3. **🔬 Strategy Benchmark**
   - Side-by-side leaderboard evaluating all classical and unsupervised strategies on pixel-accurate ground-truth masks (`Mean IoU`, `Mean Dice`, `Precision`, `Recall`).

---

## 🚀 Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Steph-The-Dev/surface-defect-detection.git
cd surface-defect-detection

# Install core package + developer QA tools (add ,ml for onnxruntime)
pip install -e ".[dev]"
```

### 2. Launch the Dashboard Locally

```bash
streamlit run streamlit_app.py
# or via Make:
make run
```

### 3. Deploy on Streamlit Community Cloud

The repository is pre-configured for **1-click deployment** on [Streamlit Community Cloud](https://share.streamlit.io/):

1. Push this repository to GitHub.
2. Sign in at **[share.streamlit.io](https://share.streamlit.io/)** and click **Create app**.
3. Select your repository, branch (`main`), and keep the default **Main file path** (`streamlit_app.py`).
4. Click **Deploy!** — Streamlit Cloud automatically reads `.python-version` (`3.12`), `requirements.txt` (headless OpenCV + ONNX Runtime), and `.streamlit/config.toml`.

### 4. Programmatic Python Usage

```python
import cv2
from src import (
    DefectDetectionPipeline,
    DefectPolarity,
    MahalanobisPatchStrategy,
    QualityGate,
)

image = cv2.imread("assets/sample_scratch.jpg")

pipeline = DefectDetectionPipeline(
    blur_kernel=5,
    morph_kernel_size=3,
    min_defect_area=8.0,
    polarity=DefectPolarity.BRIGHT_ON_DARK,
    use_tophat=True,
    tophat_kernel_size=17,
    mm_per_pixel=0.05,
)

result = pipeline.process(image, MahalanobisPatchStrategy(patch_size=7, z_threshold=3.5))
verdict = QualityGate(max_defect_percentage=1.0, max_defect_count=5).evaluate(result)

print(
    f"Passed: {verdict.passed} | Area: {result.defect_percentage:.2f}% | Regions: {len(result.regions)}"
)
```

---

## 📊 Quantitative Benchmarking

Evaluate all built-in segmentation strategies from the terminal on datasets with matching image and mask filenames (e.g., **NEU-DET**, **DAGM**, or **MVTec AD**):

```bash
python -m src.evaluate \
  --images-dir path/to/images \
  --masks-dir path/to/ground_truth_masks \
  --polarity bright_on_dark \
  --use-tophat
```

---

## 🧪 Quality Assurance & Development

The codebase enforces **100% strict static typing** (`mypy --strict`), PEP 8 linting/formatting (`ruff`), and automated unit tests (`pytest`):

| Task | Command | Make Shortcut |
| :--- | :--- | :--- |
| Run unit & integration tests | `pytest -v tests/` | `make test` |
| Lint & check formatting | `ruff check . && ruff format --check .` | `make lint` |
| Run strict static type analysis | `mypy src/ app.py tests/` | `make typecheck` |
| Run full QA gate | All of the above | `make check` |
