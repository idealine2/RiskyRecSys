"""TikHarm manifest + dataset for fine-tuning MTikGuard.

Expected layout (the Kaggle TikHarm download):
    <tikharm_dir>/Dataset/{train,val,test}/<video>.mp4      (label subfolders also work)
    <tikharm_dir>/{train,val,test}_groundtruth.csv          (filename + one 0/1 column per label)
"""
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from model import LABEL_NAMES, load_video_tensor
from text_filters import AdvancedSpamFilter, WhisperHallucinationFilter

log = logging.getLogger(__name__)


def _load_transcript(transcripts_dir: Path, video_path: Path) -> str:
    """The "text" field of <transcripts_dir>/<video_stem>.json (Whisper output), or "" if missing."""
    json_path = transcripts_dir / f"{video_path.stem}.json"
    if not json_path.exists():
        return ""
    try:
        with open(json_path, encoding="utf-8") as f:
            return json.load(f).get("text", "").strip()
    except (json.JSONDecodeError, OSError) as e:
        log.warning(f"Could not read transcript {json_path}: {e}")
        return ""


def build_manifest(split: str, dataset_dir: str | Path, transcripts_dir: str | Path | None = None,
                   ocr_file: str | Path | None = None) -> pd.DataFrame:
    """One row per video: video_path, text ("Audio: <transcript> | OCR: <ocr>"), and one 0/1 column per label.

    split: "train", "val" or "test".
    transcripts_dir: folder of Whisper <video_stem>.json files. None -> empty transcripts.
    ocr_file: .jsonl with columns vid, ocr. None -> empty OCR text.
    """
    dataset_dir = Path(dataset_dir)
    split_dir = dataset_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"No such TikHarm split directory: {split_dir}")
    transcripts_dir = Path(transcripts_dir) if transcripts_dir else None

    ocr_by_vid = {}
    if ocr_file:
        ocr_df = pd.read_json(ocr_file, orient="records", lines=True, dtype={"vid": str})
        ocr_by_vid = dict(zip(ocr_df["vid"].astype(str), ocr_df["ocr"]))

    transcript_filter, ocr_filter = WhisperHallucinationFilter(), AdvancedSpamFilter()
    gt_csv = dataset_dir.parent / f"{split}_groundtruth.csv"
    gt = pd.read_csv(gt_csv)

    rows, n_missing = [], 0
    for _, g in gt.iterrows():
        video_path = split_dir / g["filename"]
        if not video_path.exists():  # fall back to label subfolders
            video_path = split_dir / next(n for n in LABEL_NAMES if g[n] == 1) / g["filename"]
        if not video_path.exists():
            n_missing += 1
            continue
        ocr = ocr_by_vid.get(video_path.stem, "")
        ocr = ocr_filter.process_text(ocr if isinstance(ocr, str) else "")
        transcript = _load_transcript(transcripts_dir, video_path) if transcripts_dir else ""
        transcript = transcript_filter.filter_text(transcript)
        rows.append({"video_path": video_path, "text": f"Audio: {transcript} | OCR: {ocr}",
                     **{name: int(g[name]) for name in LABEL_NAMES}})
    if n_missing:
        log.warning(f"TikHarm {split}: {n_missing} videos in {gt_csv.name} not found on disk")
    return pd.DataFrame(rows, columns=["video_path", "text", *LABEL_NAMES])


class VideoTextDataset(Dataset):
    """Tokenized text + frame tensor + multi-hot label per video.

    cache_dir: decoded frame tensors are cached there as <video_stem>.pt (~4.8MB/video), so
    only the first epoch pays for cv2 decoding. Use a separate folder per split.
    """

    def __init__(self, manifest: pd.DataFrame, tokenizer, max_frames: int, image_size: int,
                 cache_dir: str | Path | None = None):
        self.manifest = manifest.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_frames = max_frames
        self.image_size = image_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_pixel_values(self, video_path: Path) -> torch.Tensor:
        if self.cache_dir is None:
            return load_video_tensor(video_path, self.max_frames, self.image_size)
        cache_path = self.cache_dir / f"{Path(video_path).stem}.pt"
        if cache_path.exists():
            return torch.load(cache_path)
        pixel_values = load_video_tensor(video_path, self.max_frames, self.image_size)
        torch.save(pixel_values, cache_path)
        return pixel_values

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        text_inputs = self.tokenizer(row["text"] or "", max_length=64, truncation=True,
                                     padding="max_length", return_tensors="pt")
        return {
            "pixel_values": self._load_pixel_values(row["video_path"]),
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
            "labels": torch.tensor([row[name] for name in LABEL_NAMES], dtype=torch.float32),
        }
