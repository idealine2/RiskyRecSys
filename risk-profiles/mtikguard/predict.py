"""Score videos with MTikGuard and write per-label probabilities to a CSV.

    python predict.py <video_dir> <transcripts> <ocr.jsonl> [--output_file scores.csv]

transcripts: a .jsonl file (columns: vid, transcript) or a directory of <vid>.json Whisper outputs.
ocr.jsonl:   columns vid, ocr.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from model import FINETUNED_CHECKPOINT, MTikGuard


def load_transcripts(path: Path) -> dict[str, str]:
    """Video id -> transcript text."""
    if path.is_dir():
        out = {}
        for f in path.glob("*.json"):
            with open(f, encoding="utf-8") as fh:
                out[f.stem] = json.load(fh).get("text", "").strip()
        return out
    df = pd.read_json(path, orient="records", lines=True, dtype={"vid": str})
    return dict(zip(df["vid"].astype(str), df["transcript"]))


def load_ocr(path: Path) -> dict[str, str]:
    df = pd.read_json(path, orient="records", lines=True, dtype={"vid": str})
    return dict(zip(df["vid"].astype(str), df["ocr"]))


def main():
    ap = argparse.ArgumentParser(description="Score videos with MTikGuard")
    ap.add_argument("video_dir", type=Path)
    ap.add_argument("transcript_file", type=Path)
    ap.add_argument("ocr_file", type=Path)
    ap.add_argument("--model_ckp", type=Path, default=FINETUNED_CHECKPOINT,
                    help="Folder with config.json and model.safetensors")
    ap.add_argument("--output_file", type=Path, default=Path("mtikguard_scores.csv"))
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N videos (for testing)")
    args = ap.parse_args()

    transcripts = load_transcripts(args.transcript_file)
    ocr = load_ocr(args.ocr_file)
    mtg = MTikGuard(args.model_ckp).eval()

    tasks = sorted(p.stem for p in args.video_dir.glob("*.mp4"))
    if args.limit:
        tasks = tasks[:args.limit]

    scores = {}
    for vid in tqdm(tasks):
        scores[vid] = mtg.predict(args.video_dir / f"{vid}.mp4", transcripts.get(vid) or "", ocr.get(vid) or "")["probabilities"]

    df = pd.DataFrame.from_dict(scores, orient="index")
    df.to_csv(args.output_file)
    print(f"Wrote {len(df)} rows to {args.output_file}")


if __name__ == "__main__":
    main()
