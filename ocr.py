"""Project 4: basic text recognition with OpenCV pre-processing and Tesseract OCR."""
import argparse
import difflib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytesseract

# Windows users: set TESSERACT_CMD if tesseract.exe is not on PATH.
if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


def estimate_skew(gray):
    """Return the rotation (degrees) that makes the text rows sharpest."""
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    h, w = ink.shape

    def score(angle):
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rows = cv2.warpAffine(ink, matrix, (w, h)).sum(axis=1, dtype=np.float64)
        return np.var(rows)

    return float(max(np.arange(-10, 10.25, 0.25), key=score))


def preprocess(image):
    """Grayscale -> Gaussian blur -> deskew -> adaptive threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    angle = estimate_skew(blurred)
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    straight = cv2.warpAffine(blurred, matrix, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    binary = cv2.adaptiveThreshold(straight, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    color = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
    return gray, binary, color, angle


def recognise(binary, psm):
    """Return every word Tesseract found, with its confidence and box."""
    data = pytesseract.image_to_data(binary, config=f"--oem 3 --psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if text.strip() and conf >= 0:
            words.append({
                "text": text.strip(),
                "confidence": conf,
                "box": [data[k][i] for k in ("left", "top", "width", "height")],
                "line": (data["block_num"][i], data["par_num"][i], data["line_num"][i]),
            })
    return words


def to_text(words):
    lines = {}
    for word in words:
        lines.setdefault(word["line"], []).append(word["text"])
    return "\n".join(" ".join(line) for line in lines.values())


def similarity(found, expected):
    """Character-level similarity (0-100) after normalising whitespace."""
    a, b = " ".join(found.split()), " ".join(expected.split())
    return 100 * difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def main():
    parser = argparse.ArgumentParser(description="Basic OCR pipeline")
    parser.add_argument("image", help="input image path")
    parser.add_argument("--psm", type=int, default=6, help="page segmentation mode")
    parser.add_argument("--min-conf", type=float, default=80, help="confidence gate (%%)")
    parser.add_argument("--truth", help="text file with the expected text")
    parser.add_argument("--out", default="output", help="output folder")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"cannot read image: {args.image}")

    gray, binary, annotated, angle = preprocess(image)
    words = recognise(binary, args.psm)
    kept = [w for w in words if w["confidence"] >= args.min_conf]
    dropped = [w for w in words if w["confidence"] < args.min_conf]

    for word in kept:
        x, y, w, h = word["box"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 140, 0), 2)
        cv2.putText(annotated, f'{word["confidence"]:.0f}%', (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)

    text = to_text(kept)
    mean = lambda items: round(sum(w["confidence"] for w in items) / len(items), 2) if items else 0.0
    report = {
        "input": Path(args.image).as_posix(),
        "correction_angle_degrees": angle,
        "words_detected": len(words),
        "words_accepted": len(kept),
        "words_rejected": [{"text": w["text"], "confidence": w["confidence"]} for w in dropped],
        "mean_confidence_all": mean(words),
        "mean_confidence_accepted": mean(kept),
        "passes_gate": bool(kept) and mean(kept) >= args.min_conf,
    }
    if args.truth:
        expected = Path(args.truth).read_text(encoding="utf-8")
        report["character_similarity_percent"] = round(similarity(text, expected), 2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "1_grayscale.png"), gray)
    cv2.imwrite(str(out / "2_threshold.png"), binary)
    cv2.imwrite(str(out / "3_annotated.png"), annotated)
    (out / "recognized_text.txt").write_text(text + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== RECOGNIZED TEXT ===")
    print(text or "(nothing passed the confidence gate)")
    print("\n=== REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
