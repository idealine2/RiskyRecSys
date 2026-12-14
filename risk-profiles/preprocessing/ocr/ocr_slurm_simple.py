from paddleocr import PaddleOCR, TextRecognition
import logging
import cv2
import numpy as np
import zipfile
from pathlib import Path
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple
import re
from difflib import SequenceMatcher


_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
log = logging.getLogger(__name__)

OCR_MODEL_VERSION = "PP-OCRv6_medium_rec"

def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Run OCR on images using SLURM.")
    parser.add_argument("-input_dir",
        type=str,
        required=True,
        help="Directory containing input images.",
    )
    parser.add_argument("-dst_file",
        type=str,
        required=True,
        help="File to save OCR results.",
    )
    parser.add_argument("--model_version",
        type=str,
        default=OCR_MODEL_VERSION,
        help="Version of the OCR model to use.",
    )
    parser.add_argument("--model_dir",
        type=str,
        default=None,
        help="Local directory with the downloaded model (for nodes without internet).",
    )
    parser.add_argument("--tasklist", type=Path, required=False)
    return parser.parse_args()

def iter_frames(source: Path) -> list[np.array]:
    """
    Yield frames (BGR ndarrays) of one video in name order. ``source`` is either a folder of images or a ``.zip``
    archive of images (see pack_frames.py), so one file open covers every frame of the video.
    """
    res = []
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            names = sorted(n for n in zf.namelist() if Path(n).suffix.lower() in _IMG_EXTS)
            for n in names:
                img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    res.append(img)
                else: print(f"Failed to decode {n}")
    else:
        for p in sorted(p for p in source.iterdir() if p.suffix.lower() in _IMG_EXTS):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                res.append(img)
    return res

def build_ocr(model_dir: Optional[str] = None) -> PaddleOCR:
    log.info(f"Building OCR model: PP-OCRv6_medium")
    model = PaddleOCR(
        enable_mkldnn=False, #device != "cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_recognition_model_dir=f"{model_dir}/PP-OCRv6_medium_rec" if model_dir else None,
        text_detection_model_dir=f"{model_dir}/PP-OCRv6_medium_det" if model_dir else None,
        text_rec_score_thresh=0.65,  # low-confidence lines are dropped by the pipeline itself
    )
    return model

def append_result(dst_file: Path, vid: str, text: str, conf: float) -> None:
    """Append one result line: a killed job loses at most the line in flight."""
    with open(dst_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"vid": vid, "ocr": text, "confidence": conf}, ensure_ascii=False) + "\n")



# ==========================================================================================
# CLEANING
# - clean_text - whitespaces
# - similarity matching - fuzzy match
# - frame_lines - return lists, taking out low-confidence results
# ==========================================================================================
_WS_RE = re.compile(r"\s+")
_PUNCT_RUN_RE = re.compile(r"[^\w\s]{2,}")          # runs of stray punctuation (OCR noise)
_EDGE_PUNCT = " \t\r\n\"'`~^*_=|<>()[]{}.,;:!?/\\-"


def clean_text(text: str) -> str:
    """
    Normalise whitespace and strip punctuation noise from a single OCR fragment.
    :param text: Text to clean.
    """
    text = text.replace("\n", " ").replace("\r", " ")
    text = _PUNCT_RUN_RE.sub(" ", text)             # collapse runs of stray punctuation
    text = _WS_RE.sub(" ", text)                    # collapse whitespace
    return text.strip(_EDGE_PUNCT).strip()

# Scripts written without spaces between words: Han, kana (incl. the long-vowel mark), halfwidth kana, Thai.
_NOSPACE_CHARS = r"぀-ヿ㐀-䶿一-鿿ｦ-ﾟ฀-๿"


def collapse_repeats(text: str, min_repeats: int = 5, max_phrase_words: int = 8, max_phrase_chars: int = 8) -> str:
    """
    Collapse a word or phrase repeated back-to-back at least ``min_repeats`` times into one copy
    ('TNT TNT TNT TNT TNT' -> 'TNT', 'I win I win I win I win I win' -> 'I win').
      - space-separated text: whole words/phrases, case-insensitive;
      - no-space scripts (Chinese, Japanese, Thai): runs of characters, e.g. '哈哈哈哈哈哈' -> '哈',
        'ありがとうありがとう...' -> 'ありがとう'.
    The shortest repeating unit wins, and runs shorter than ``min_repeats`` are left alone.
    """
    word_pat = re.compile(
        rf"(?<!\S)(\S+(?:\s+\S+){{0,{max_phrase_words - 1}}}?)(?:\s+\1(?=\s|$)){{{min_repeats - 1},}}",
        re.IGNORECASE,
    )
    char_pat = re.compile(rf"([{_NOSPACE_CHARS}]{{1,{max_phrase_chars}}}?)\1{{{min_repeats - 1},}}")
    return char_pat.sub(r"\1", word_pat.sub(r"\1", text))

def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def _merge_overlap(a: str, b: str) -> Optional[str]:
    """
    Merge ``b`` into ``a`` when a word-suffix of ``a`` equals a word-prefix of ``b``.
    """
    aw, bw = a.split(), b.split()
    a_low = [w.lower() for w in aw]
    b_low = [w.lower() for w in bw]
    for k in range(min(len(aw), len(bw)), 0, -1):
        if a_low[-k:] == b_low[:k]:
            return " ".join(aw + bw[k:])
    return None

@dataclass
class Line:
    """One recognised text line. ``box`` is (x0, y0, x1, y1) normalised to [0, 1], or None if unknown."""
    text: str
    conf: float
    box: Optional[Tuple[float, float, float, float]]
    frame: int


def frame_lines(results: List[dict], frames: List[np.ndarray]) -> List[List[Line]]:
    """
    Convert PaddleOCR pipeline results (one per frame) into cleaned ``Line`` lists, one list per frame.
    Each result holds parallel ``rec_texts`` / ``rec_scores`` / ``rec_boxes`` (xyxy, pixels).
    """
    per_frame: List[List[Line]] = []
    for i, (res, img) in enumerate(zip(results, frames)):
        h, w = img.shape[:2]
        texts = list(res["rec_texts"])
        scores = list(res["rec_scores"])
        boxes = np.asarray(res["rec_boxes"]) if "rec_boxes" in res else None
        if boxes is not None and len(boxes) != len(texts):
            boxes = None                                   # misaligned: fall back to text-only matching

        lines: List[Line] = []
        for j, (text, score) in enumerate(zip(texts, scores)):
            text = clean_text(text)
            if not text:
                continue
            box = None
            if boxes is not None:
                x0, y0, x1, y1 = (float(v) for v in boxes[j][:4])
                box = (x0 / w, y0 / h, x1 / w, y1 / h)
            lines.append(Line(text, float(score), box, i))
        per_frame.append(lines)
    return per_frame


def _region_overlap(a: Optional[tuple], b: Optional[tuple]) -> float:
    """Intersection area divided by the smaller box's area (1.0 if either box is unknown)."""
    if a is None or b is None:
        return 1.0
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / max(smaller, 1e-9)


def dedupe_lines(per_frame: List[List[Line]], sim_threshold: float, region_threshold: float) -> List[Line]:
    """
    Collapse lines repeated across frames. A line is only compared with earlier lines whose box lies in a
    similar region (overlap >= ``region_threshold``); text elsewhere in the frame is a different line.
    Within a region: a longer text replaces the one it contains, and near-duplicates keep the more confident one.
    """
    kept: List[Line] = []
    for lines in per_frame:
        for ln in lines:
            matched = False
            for k in kept:
                if k.frame >= ln.frame:                    # never merge lines of the same frame
                    continue
                if _region_overlap(k.box, ln.box) < region_threshold:
                    continue
                k_low, n_low = k.text.lower(), ln.text.lower()
                if k_low in n_low:                         # new line is the fuller version
                    k.text, k.conf, k.box = ln.text, ln.conf, ln.box
                elif n_low in k_low:
                    pass
                elif _similarity(ln.text, k.text) >= sim_threshold:
                    if ln.conf > k.conf:
                        k.text, k.conf, k.box = ln.text, ln.conf, ln.box
                else:
                    continue
                k.frame = ln.frame                         # refresh so the next frame compares with the latest
                matched = True
                break
            if not matched:
                kept.append(ln)
    return kept


def process_ocr_lines(per_frame: List[List[Line]], sim_threshold: float = 0.7,
                      region_threshold: float = 0.5) -> Tuple[str, float]:
    """
    Turn per-frame OCR lines into (text, mean confidence):
      1. drop repeats across frames (same region + similar text, see ``dedupe_lines``),
      2. merge consecutive lines that overlap at their word boundaries.
    """
    kept = dedupe_lines(per_frame, sim_threshold, region_threshold)
    if not kept:
        return "", -1.0

    merged, merged_box = kept[0].text, kept[0].box
    out: List[str] = []
    for ln in kept[1:]:
        combined = None
        if _region_overlap(merged_box, ln.box) >= region_threshold:   # only merge fragments of the same region
            combined = _merge_overlap(merged, ln.text)
        if combined is not None:
            merged = combined
        else:
            out.append(merged)
            merged, merged_box = ln.text, ln.box
    out.append(merged)
    text = collapse_repeats(_WS_RE.sub(" ", " ".join(out)).strip())
    return text, float(np.mean([k.conf for k in kept]))

# ==========================================================================================
# MAIN
# ==========================================================================================


def main():
    args = parse_args()

    print("Starting OCR")

    import paddle
    device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
    sim_thresh = 0.7        # text similarity to count as a repeat
    region_thresh = 0.5     # box overlap to count as the same region

    dst_file = Path(args.dst_file)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    keyframe_dir = Path(args.input_dir)
    if not keyframe_dir.exists():
        raise FileNotFoundError(f"Could not find keyframe directory: {args.input_dir}")

    existing = set()
    if dst_file.exists():
        with open(dst_file, "r", encoding="utf-8") as f:
            existing = {json.loads(line)["vid"] for line in f if line.strip()}

    tasklist = args.tasklist
    if tasklist:
        with(open(tasklist, "r")) as f:
            t = f.read().splitlines()
            tasks = sorted(f for f in keyframe_dir.glob("*.zip") if (f.stem in t) and (f.stem not in existing))
    else:
        tasks = sorted(f for f in keyframe_dir.glob("*.zip") if f.stem not in existing)
    print(f"{len(tasks)} files to process ({len(existing)} already done).")

    model = build_ocr(args.model_dir)
    failed = []

    for t in tasks:
        print(f"Processing {t}")
        try:
            frames = iter_frames(t)
            output = list(model.predict(frames))               # one result dict per frame
            per_frame = frame_lines(output, frames)
            text, conf = process_ocr_lines(per_frame, sim_thresh, region_thresh)
            append_result(dst_file, t.stem, text, conf)
        except Exception as e:
            print(f"Error processing {t.name}: {e}")
            failed.append(t.name)
    print("Finished OCR.")
    print(f"Failed to process {len(failed)} files: \n{failed}")


if __name__ == "__main__":
    main()