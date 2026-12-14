"""Transcribe a folder of .wav files with faster-whisper (CTranslate2).

Drop-in replacement for whisper.py: same CLI flags, same JSONL output
({"vid": ..., "transcript": ...}), same resume-on-restart behaviour.
"""
import argparse
import json
import re
from pathlib import Path
import torch
import time

from faster_whisper import WhisperModel, BatchedInferencePipeline


def _append_result(dst_file: Path, vid: str, text: str) -> None:
    """Append one result line: a killed job loses at most the line in flight."""
    with open(dst_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"vid": vid, "transcript": text}, ensure_ascii=False) + "\n")


def strip_repetition_tail(text: str, min_repeats: int = 3, max_group: int = 30,
                          keep_one: bool = True) -> str:
    """Remove a looping word/phrase from the end of `text` (typical Whisper hallucination)."""
    matches = list(re.finditer(r"\S+", text))
    words = [re.sub(r"\W+", "", m.group()).lower() for m in matches]
    n_words = len(words)

    best = None  # (group_size, repeats)
    for n in range(1, min(max_group, n_words // min_repeats) + 1):
        group = words[n_words - n:]
        reps = 1
        while n_words - (reps + 1) * n >= 0 and \
                words[n_words - (reps + 1) * n : n_words - reps * n] == group:
            reps += 1
        if reps >= min_repeats and (best is None or n * reps > best[0] * best[1]):
            best = (n, reps)

    if best is None:
        return text

    n, reps = best
    first_repeat = n_words - reps * n
    last_kept = first_repeat + n if keep_one else first_repeat
    if last_kept == 0:
        return ""
    return text[:matches[last_kept - 1].end()]


def strip_char_repetition_tail(text: str, min_repeats: int = 4, max_group: int = 50,
                               keep_one: bool = True) -> str:
    """Character-level version: remove a looping character sequence from the end of `text`."""
    s = text.rstrip()
    low = s.lower()
    n_chars = len(low)

    best = None  # (group_size, repeats)
    for n in range(1, min(max_group, n_chars // min_repeats) + 1):
        group = low[n_chars - n:]
        reps = 1
        while n_chars - (reps + 1) * n >= 0 and \
                low[n_chars - (reps + 1) * n : n_chars - reps * n] == group:
            reps += 1
        if reps >= min_repeats and (best is None or n * reps > best[0] * best[1]):
            best = (n, reps)

    if best is None:
        return text

    n, reps = best
    cut = n_chars - reps * n + (n if keep_one else 0)
    return s[:cut]


def strip_hallucination_tail(text: str) -> str:
    """Apply the word-level check first, then the character-level one."""
    return strip_char_repetition_tail(strip_repetition_tail(text))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-audio_dir", type=str, required=True)
    parser.add_argument("-dst_file", type=str, required=True)
    parser.add_argument("--model_cache_dir", type=str, default=".cache/",
                        help="Writable dir for the downloaded model (default: HF_HOME).")
    parser.add_argument("--tasklist", type=str, default=None,
                        help=".txt file with file stems to do")
    parser.add_argument("--model", type=str, default="large-v3")
    parser.add_argument("-compute_type", type=str, default="float16",
                        help="float16 | int8_float16 | int8 (int8 for CPU)")
    parser.add_argument("-language", type=str, default=None,
                        help="e.g. en. Default: auto-detect per file.")
    parser.add_argument("-beam_size", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    dst_file = Path(args.dst_file)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    audio_dir = Path(args.audio_dir)
    if not audio_dir.exists():
        print("Audio dir not found: ", audio_dir)
        raise FileNotFoundError(f"Audio dir not found: {audio_dir}")

    existing = set()
    if dst_file.exists():
        print("dst_file exists, reading existing vids...")
        with open(dst_file, "r", encoding="utf-8") as f:
            existing = {json.loads(line)["vid"] for line in f if line.strip()}

    t = sorted(f.stem for f in audio_dir.glob("*.wav"))
    tasks = [f for f in t if f not in existing ]

    
    print(f"Found {len(t)} .wav files in {audio_dir}. {len(tasks)} left after checking existing.")
    if args.tasklist is not None:
        with open(args.tasklist, "r") as f:
            tasklist = f.read().splitlines()

        print(len(tasklist), "tasks in tasklist")
        tasks = [t for t in tasks if t in tasklist]

    
    print(f"{len(tasks)} files to process ({len(existing)} already done).")

    if len(tasks) == 0:
        print("No files to process.")
        exit(1)

    
    model = WhisperModel(
        args.model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type=args.compute_type,
        download_root=args.model_cache_dir,
    )
    batched_model = BatchedInferencePipeline(model=model)

    failed = []
    for audio in tasks:
        print(f"Processing {audio}...")
        try:
            audio_path = audio_dir / f"{audio}.wav"
            # segments is a lazy generator: decoding happens while iterating.
            segments, _info = batched_model.transcribe(
                str(audio_path),
                task="transcribe",
                beam_size=args.beam_size,
                language=args.language,
                vad_filter=True,                    # skips silence; silent files give ""
                condition_on_previous_text=False,   # reduces looping hallucinations
                batch_size=8,                        # 16 is the default; larger = more GPU memory
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
            _append_result(dst_file, audio, strip_hallucination_tail(text))
        except Exception as e:
            print(f"Error processing {audio}: {e}")
            failed.append(audio)

    print("Finished transcription.")
    print(f"Failed to process {len(failed)} files: \n{failed}")
