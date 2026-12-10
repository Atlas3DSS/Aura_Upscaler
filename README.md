# Aura_Upscaler

## What We Cannot Say

- `certifies_zero_unknowns: false`.
- This repository contains no test suite, CI workflow, image-quality benchmarks (such as PSNR, SSIM, or LPIPS), latency logs, or GPU/CPU hardware measurements. Runtime installation and execution on current Python, PyTorch, CUDA, or Gradio stacks are unverified.
- All code and dependency files (`main.py`, `requirements.txt`, `LICENSE`) were last modified on `2024-06-27`. `requirements.txt` pins `gradio==3.6`, `Pillow==9.1.1`, and `requests==2.28.1`, includes `uuid` (a Python 3 standard-library module whose legacy PyPI package targets Python 2.3/2.4), leaves `aura_sr` unpinned, and omits Python, PyTorch, and CUDA requirements.
- Model weights are neither stored nor revision-pinned in this repository. `main.py` loads `fal-ai/AuraSR` over the network (or from local cache) via `AuraSR.from_pretrained("fal-ai/AuraSR")` at import time. Upstream weight availability, upstream license terms, perceptual accuracy, absence of upscaling hallucinations, and fitness for production, medical, legal, or forensic imaging are outside what this repository establishes.
- Output dimensions are not guaranteed to be 4x an arbitrary input image's original resolution: `main.py` resizes every input so its longest edge is 512 px before calling `aura_sr.upscale_4x(...)`. Inputs larger than 512 px are downscaled first, and inputs smaller than 512 px are resized up via Pillow before the 4x pass.

## What We Can Falsify

| ID | Falsifiable statement | Binary kill condition | Status |
|---|---|---|---|
| F1 | `process_image` in `main.py` resizes every non-`None` input image so its longest edge equals `512` px (truncating the shorter edge via `int(...)`) before calling `aura_sr.upscale_4x(input_image)`. | Reading `main.py` shows no `512`-px resize before `upscale_4x`, or calling `process_image` on a 1024x1024 image passes 1024x1024 directly to `aura_sr.upscale_4x`. | not yet falsified |
| F2 | Every completed `process_image` call writes the upscaled result to `<uuid4>.png` in the current working directory via `upscaled_image.save(filename)`. | Completing `process_image` on a valid PIL image writes zero `.png` files in the process working directory. | not yet falsified |
| F3 | Importing or executing `main.py` calls `AuraSR.from_pretrained("fal-ai/AuraSR")` at module top level without a commit or weight-hash pin, and calls `demo.launch()` without an `if __name__ == "__main__":` guard. | `main.py` loads local bundled weights, specifies an immutable upstream revision pin, or defers model initialization and `demo.launch()` behind an entrypoint guard. | not yet falsified |
| F4 | `pip install -r requirements.txt` succeeds without modification in a clean Python 3 environment. | Running `pip install -r requirements.txt` in a fresh Python 3 virtual environment exits non-zero (for example on legacy PyPI `uuid` or stale `gradio==3.6` / `Pillow==9.1.1` pins). | untested |
| F5 | Executing `main.py` loads `fal-ai/AuraSR`, serves the Gradio UI, returns `[resized_input, upscaled_output]` for a valid uploaded image, and handles an empty (`None`) click without error. | Startup fails, a valid image click raises an exception, or clicking `"Upscale Image"` with no image raises a Gradio output-arity error because `process_image` returns scalar `None` for two declared outputs (`[input_image, output_image]`). | untested |

## What We Cannot Falsify

These items are human design, scope, and licensing commitments. They carry zero weight inside formal or empirical verdicts:

- Exposing `AuraSR` through a minimal Gradio `gr.Blocks` web form (`main.py`) instead of a CLI, batch script, or REST API.
- Normalizing inputs to a 512 px longest edge before 4x upscaling and saving `<uuid4>.png` outputs directly into the working directory.
- Wrapping the external upstream package `aura_sr` and pretrained model `fal-ai/AuraSR` rather than training or distributing custom super-resolution weights.
- Distributing this repository's wrapper code under Apache License 2.0 (`LICENSE`; its boilerplate appendix retains `[yyyy] [name of copyright owner]`, and it governs only files tracked in this repository, not upstream `aura_sr` or `fal-ai/AuraSR`).

## Overview & Repository Contents

4x aura upscaler in a simple gradio interface, wrapping the upstream `aura_sr` package and `fal-ai/AuraSR` pretrained model.

Tracked files in this repository:

- `main.py` — 59-line Gradio `gr.Blocks` app that initializes `AuraSR.from_pretrained("fal-ai/AuraSR")` at top level, resizes uploaded PIL images to a 512 px longest edge, calls `aura_sr.upscale_4x(...)`, saves `<uuid4>.png` to the working directory, and launches the UI via `demo.launch()`. Also defines an unused helper `load_image_from_url(url)` and returns scalar `None` when `input_image is None` for a two-output button callback (`[input_image, output_image]`).
- `requirements.txt` — Lists `uuid`, `gradio==3.6`, `aura_sr`, `Pillow==9.1.1`, and `requests==2.28.1` (pinned `2024-06-27`; does not pin `aura_sr`, Python, PyTorch, or CUDA).
- `LICENSE` — Apache License 2.0 text.
- `README.md` — Project epistemic bounds and overview.

Upstream attribution: super-resolution inference is performed by the external `aura_sr` library and `fal-ai/AuraSR` weights, neither of which is authored or hosted in this repository.

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
