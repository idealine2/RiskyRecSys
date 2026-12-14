"""Extract HuBERT features for MF-SVFND.

Writes <output_dir>/<video_id>.npy  (np.save of a [num_frames, 1024] float32 array)
The 1024-d output matches `audio_dim` in model/MFSVFND.py (needs a *large* HuBERT).
"""
import argparse
import os
import tempfile
from pathlib import Path

# librosa's numba-cached functions need a writable cache dir; inside a read-only container image (/opt/venv)
# numba fails with "cannot cache function ...: no locator available". Must be set before importing librosa.
# os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", tempfile.gettempdir()), "numba_cache"))

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import HubertModel, Wav2Vec2FeatureExtractor

SAMPLE_RATE = 16000
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
DEFAULT_MODEL = "facebook/hubert-large-ls960-ft"

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def is_valid_npy(path):
    try:
        np.load(path, mmap_mode="r")
        return True
    except Exception:
        return False


def extract_hubert_features(audio_dir, output_dir, model_name=DEFAULT_MODEL, overwrite=False):
    audio_dir, output_dir = Path(audio_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name).to(device).eval()

    audio_files = sorted(f for f in audio_dir.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    failed = []
    for audio_file in tqdm(audio_files):
        out_file = output_dir / f"{audio_file.stem}.npy"
        if out_file.exists() and not overwrite and is_valid_npy(out_file):
            continue
        try:
            y, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
            inputs = processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                hidden = model(inputs.input_values.to(device)).last_hidden_state  # [1, T, 1024]
            # write to a temp file first so an interrupted/out-of-space write never leaves a truncated .npy
            tmp_file = out_file.with_name(out_file.name + ".tmp")
            with open(tmp_file, "wb") as fh:
                np.save(fh, hidden[0].cpu().numpy())
            tmp_file.replace(out_file)
        except Exception as e:
            failed.append(audio_file.name)
            print(f"Failed on {audio_file.name}: {e}")

    if failed:
        print(f"{len(failed)} files failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-audio_dir", help="Folder containing audio files")
    parser.add_argument("-output_dir", help="Folder to write <video_id>.npy features into")
    parser.add_argument("-model", help="HF model name or local path (must be hubert-large)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract files that already have output")
    args = parser.parse_args()

    extract_hubert_features(args.audio_dir, args.output_dir, args.model, args.overwrite)
