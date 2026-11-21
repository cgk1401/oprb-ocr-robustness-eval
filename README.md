# oprb-ocr-robustness-eval

Zero-shot evaluation pipeline comparing lightweight **Vision-Language Models (VLMs)** and **2-stage OCR models** on the **OPRB (Occluded Pages Restoration Benchmark)** test set (`kpurkayastha/OPRB`: 9,000 pages — 6,000 `text` + 3,000 `nontext`).

## Models Included

| Slug (`--model`) | Category | Model / Pipeline | Notes |
|---|---|---|---|
| `qwen25_vl_3b` | VLM | `Qwen/Qwen2.5-VL-3B-Instruct` | 4-bit NF4 by default; pass `--no-4bit` for `bfloat16` (much faster on high-VRAM GPUs) |
| `internvl3_1b` | VLM | `OpenGVLab/InternVL3-1B-hf` | Native `transformers` support (~1.1B params) |
| `got_ocr2` | VLM | `stepfun-ai/GOT-OCR-2.0-hf` | Plain-text OCR mode (`format=False`) by default |
| `doctr` | OCR | `docTR` (`db_resnet50` + `crnn_vgg16_bn`) | PyTorch two-stage document OCR |
| `easyocr` | OCR | `EasyOCR` (`CRAFT` + `CRNN`) | PyTorch two-stage OCR |
| `paddleocr` | OCR | `PaddleOCR` (`PP-OCRv5` / `PP-OCRv4`) | Run in an isolated virtualenv to avoid dependency conflicts |

---

## Project Structure

```text
├── src/
│   ├── dataset.py          # Download/extract OPRB test split to /tmp, parse metadata, read 10-col GT
│   ├── metrics.py          # NFKC/casefold normalization, CER, WER, bag-of-words P/R/F1
│   ├── runner.py           # Shared eval loop, GPU timing, O(1) CSV checkpointing & resume
│   └── dataset_stats.py    # Descriptive statistics for all 9,000 test pages
├── models/
│   ├── base.py             # BaseOCRModel interface, VLM decoding, OCR reading-order sorting
│   ├── vlm_qwen25_vl.py
│   ├── vlm_internvl.py
│   ├── vlm_got_ocr2.py
│   ├── ocr_doctr.py
│   ├── ocr_easyocr.py
│   └── ocr_paddle.py
├── scripts/
│   └── run_eval.py         # Unified CLI & lazy model factory
└── tests/                  # Unit tests (python -m unittest discover -s tests -v)
```

---

## Run Guide (Molab / Linux GPU)

> **Storage Note:** Large files (> 1 GB) are cleared when a Molab session shuts down. By default, OPRB images are stored in `/tmp/oprb_test` and model weight caches in `/tmp/oprb_cache`, keeping the workspace light for CSV/JSON outputs in `results/`.

### 1. Environment 1 Setup (Dataset Stats + 3 VLMs + `docTR` + `EasyOCR`)

Verify CUDA GPU availability and create a virtualenv in `/tmp` (using `--system-site-packages` reuses preinstalled CUDA PyTorch if available):

```bash
python -c "import torch; print('Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

python -m venv --system-site-packages /tmp/venv_main
source /tmp/venv_main/bin/activate

pip install -U pip
pip install "transformers>=4.53,<5" "accelerate>=1.0" "bitsandbytes>=0.45" \
            "huggingface_hub>=0.30" "jiwer>=3.0" tqdm Pillow torchvision \
            "python-doctr[torch]" easyocr
```

Verify unit tests pass with `jiwer` installed:

```bash
python -m unittest discover -s tests -v
```

---

### 2. Download OPRB Test Set & Compute Dataset Statistics

Downloads only `test/text/{img,gt}.tar.gz` (6,000 pages) and `test/nontext/{img,gt}.tar.gz` (3,000 pages) into `/tmp/oprb_test`, then saves `results/dataset_stats.json` and `results/dataset_by_*.csv`:

```bash
python -m src.dataset_stats --download --output-dir results
```

*(If `/tmp/oprb_test` is already extracted in the current session, omit `--download`.)*

---

### 3. Smoke Test (5 samples per category = 10 pages)

Always smoke test into a separate `results_smoke*` folder first so `results/` stays clean for the full 9,000-image benchmark:

```bash
python scripts/run_eval.py --model doctr --max-samples 5 --no-download --output-dir results_smoke
python scripts/run_eval.py --model easyocr --max-samples 5 --no-download --output-dir results_smoke
python scripts/run_eval.py --model got_ocr2 --max-samples 5 --no-download --output-dir results_smoke
python scripts/run_eval.py --model internvl3_1b --max-samples 5 --no-download --output-dir results_smoke
python scripts/run_eval.py --model qwen25_vl_3b --no-4bit --max-samples 5 --no-download --output-dir results_smoke_bf16
```

Quickly inspect sample predictions and truncation flags:

```bash
python -c "
import csv
for slug, folder in [('doctr', 'results_smoke'), ('qwen25_vl_3b', 'results_smoke_bf16')]:
    rows = list(csv.DictReader(open(f'{folder}/{slug}/per_image_results.csv')))
    print('===', slug, '===')
    for r in rows[:2]:
        print(r['sample_id'], '| WER:', round(float(r['wer']), 3), '| F1:', round(float(r['token_f1']), 3), '| trunc:', r['possibly_truncated'])
        print('  PRED[:150]:', repr(r['prediction'][:150]))
"
```

---

### 4. Full 9,000-Image Evaluation (Environment 1)

Run faster OCR models first, then VLMs. Adding `--zip-results` creates `results/<slug>.zip` for easy download:

```bash
# PyTorch OCR models
python scripts/run_eval.py --model doctr --no-download --zip-results
python scripts/run_eval.py --model easyocr --no-download --zip-results

# VLMs
python scripts/run_eval.py --model got_ocr2 --no-download --zip-results
python scripts/run_eval.py --model internvl3_1b --no-download --zip-results
python scripts/run_eval.py --model qwen25_vl_3b --no-4bit --no-download --zip-results
```

> **Resume / Restart:** Progress is saved per image to `results/<slug>/per_image_results.csv`. If a session stops early, re-run the **exact same command** to resume from the last finished image and retry any failed rows. Pass `--no-resume` only if you want to overwrite previous results and start from 0.

---

### 5. Environment 2 Setup & Run (`PaddleOCR`)

Use a clean virtualenv without `--system-site-packages` so `paddlepaddle` / `paddleocr` never conflicts with `transformers`:

```bash
deactivate
python -m venv /tmp/venv_paddle
source /tmp/venv_paddle/bin/activate

pip install -U pip
pip install paddlepaddle-gpu paddleocr "jiwer>=3.0" "huggingface_hub>=0.30" tqdm Pillow

# Smoke test
python scripts/run_eval.py --model paddleocr --max-samples 5 --no-download --output-dir results_smoke

# Full 9,000 images
python scripts/run_eval.py --model paddleocr --no-download --zip-results
```

*(If `paddlepaddle-gpu` does not match the container CUDA version, install the matching PaddlePaddle wheel or CPU package `paddlepaddle` as fallback.)*

---

### 6. Save Outputs

Before closing the session, download these lightweight files to your local machine:
- `results/dataset_stats.json` and `results/dataset_by_*.csv`
- `results/*.zip` (contains `per_image_results.csv`, `summary_by_*.csv`, and `run_config.json` for each model)

---

## Common CLI Flags (`scripts/run_eval.py`)

- `--model`: `doctr`, `easyocr`, `got_ocr2`, `internvl3_1b`, `paddleocr`, `qwen25_vl_3b`
- `--categories`: `text` and/or `nontext` (default: both)
- `--max-samples N`: limit to `N` pages per category for quick tests
- `--data-root PATH`: dataset directory (default: `/tmp/oprb_test`)
- `--output-dir PATH`: output root directory (default: `results`)
- `--cache-dir PATH`: model weight cache directory (default: `/tmp/oprb_cache`)
- `--no-download`: skip Hugging Face dataset download when already extracted
- `--no-resume`: discard prior checkpoint rows and evaluate from scratch
- `--no-retry-errors`: skip previously failed rows when resuming
- `--no-4bit`: run `qwen25_vl_3b` in `bfloat16` instead of 4-bit NF4
- `--max-new-tokens N`: override VLM generation token limit (default: `2048`)
- `--formatted`: enable Markdown/LaTeX mode on `got_ocr2` (default: plain text)
- `--min-confidence FLOAT`: confidence threshold for OCR boxes (default: `0.0`)
- `--ocr-version STR`: PaddleOCR version (`PP-OCRv5` or `PP-OCRv4`)
- `--zip-results`: archive `results/<slug>/` into `results/<slug>.zip`
