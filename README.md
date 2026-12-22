# Basic Text Recognition (OCR)

DecodeLabs Artificial Intelligence, Project 4 (Path 1: OCR).
A Python pipeline that reads text from an image with OpenCV and the pre-trained Tesseract engine.

## Pipeline
1. **Input:** load the image.
2. **Grayscale:** remove colour information.
3. **Gaussian blur:** reduce noise.
4. **Deskew:** find the angle that gives the sharpest text rows (search range ±10°).
5. **Adaptive threshold:** black-and-white image that copes with uneven lighting.
6. **Recognition:** Tesseract (`--oem 3 --psm 6`).
7. **Confidence filter:** keep only words scoring 80% or more; rejected words are listed in the report.
8. **Output:** text, annotated image and JSON report.

## Setup
Install the Tesseract engine (pip does not install it):

- Windows: use the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki). If it is not on PATH, run in PowerShell:
  `$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"`
- Ubuntu: `sudo apt install tesseract-ocr`
- macOS: `brew install tesseract`

Then:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python make_sample.py
python ocr.py samples/invoice.png --truth samples/invoice.txt
python -m pytest
```
For your own image: `python ocr.py path/to/image.png --psm 3`

PSM: 3 = automatic layout, 6 = single block, 7 = single line, 11 = sparse text.

## Sample input
![Sample input](samples/invoice.png)

## Output
![Annotated output](output/3_annotated.png)

```
INVOICE NUMBER 0042
DATE 2026-10-27
ITEM SERVER RACK UNIT
QUANTITY 2
TOTAL AMOUNT 499.00
THANK YOU FOR YOUR BUSINESS
```

| Metric | Result |
|---|---|
| Words detected / accepted | 19 / 19 |
| Mean confidence | 95.84% |
| Character similarity to expected text | 100% |
| Correction angle | -3.0° |

Full details: [`output/report.json`](output/report.json)

## Limitations
- The sample is computer generated (with added tilt, shadow and noise). Real photos and handwriting will score lower.
- Confidence is Tesseract's own estimate, not proof of correctness. Use `--truth` to check against known text.
- Words below the threshold are left out of the text, so check `words_rejected`.
