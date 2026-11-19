# Surface Defect Detection
 
[![CI](https://github.com/Steph-The-Dev/surface-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Steph-The-Dev/surface-defect-detection/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-blue.svg)](http://mypy-lang.org/)
 
An interactive tool for detecting surface defects such as scratches and dents with classical computer vision. You upload an image, tune the pipeline in the sidebar and see each processing stage side by side.
 
The project comes from my background in color grading, where reading histograms and separating signal from noise is daily work. Here the same thinking is applied to a simple inspection task, with clean, tested code as a base for later learning-based methods.
 
<!-- Add a screenshot of the Streamlit app here, e.g. docs/screenshot.png -->
 
## Pipeline
 
```text
BGR image → grayscale → Gaussian blur → thresholding → opening + closing → contours (area filter) → metrics
```
 
1. **Preprocessing:** Conversion to grayscale and Gaussian blur (adjustable kernel) to suppress sensor noise and fine texture.
2. **Thresholding:** Three interchangeable strategies, implemented with the Strategy Pattern:
   - **Otsu (global):** Chooses the threshold that minimizes intra-class variance. Works well when the histogram is clearly bimodal.
   - **Adaptive (local):** Gaussian-weighted threshold per neighborhood (default 11×11). More robust to uneven lighting and reflections.
   - **Manual (global):** Fixed threshold for direct comparison.
3. **Morphological cleaning:** Opening removes isolated noise pixels, closing fills small gaps inside defects.
4. **Contour analysis:** External contours (Suzuki & Abe, 1985, via OpenCV), filtered by a minimum area.
5. **Metrics:** Defect area in percent of the image, number of detected regions, applied threshold and the grayscale histogram.
## Dashboard
 
The Streamlit app shows original, cleaned mask and highlighted defects next to each other, plus the intensity histogram. All parameters (blur kernel, threshold method, neighborhood size, C constant, morphology kernel, minimum area) can be changed live.
 
The PASS/FAIL indicator uses a fixed demo rule (defect area > 1 %) and is not a calibrated quality criterion.
 
## Project structure
 
```text
surface-defect-detection/
├── app.py                 # Streamlit dashboard
├── src/vision.py          # Pipeline and threshold strategies
├── tests/test_vision.py   # Unit tests on synthetic images
├── assets/                # Synthetic sample image
├── Makefile               # setup, test, lint, typecheck, run
├── pyproject.toml         # ruff, mypy, pytest configuration
└── requirements.txt
```
 
## Getting started
 
```bash
conda create --name surface-inspection python=3.10
conda activate surface-inspection
make setup
make run
```
 
A synthetic test image is included at `assets/sample_scratch.jpg`.
 
## Development
 
```bash
make test        # pytest with coverage
make lint        # ruff
make typecheck   # mypy (strict)
make format      # ruff format
```
 
CI runs lint, type checking and tests on every push and pull request.
 
## Limitations
 
- **No evaluation on real data yet.** The pipeline has only been tested on a synthetic image and in unit tests. There are no precision/recall figures.
- **Assumes dark defects on a lighter surface** (inverted binary thresholding). Bright defects or strongly textured surfaces need different settings or a different approach.
- **Parameters are tuned by hand.** What works for one image may not transfer to another lighting setup — a classic domain shift problem.
- **Not a production inspection system.** This is a learning and demonstration project.
## Next steps
 
- Evaluate on a public dataset (e.g. NEU-DET or MVTec AD) and report precision and recall per threshold strategy.
- Compare the classical pipeline with a learning-based baseline using the same interface.
 
