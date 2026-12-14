"""
Extract MAE (ViT-Large) frame features for the metaharm keyframes.

Reads   data/metaharm/keyframes_subset/<video_id>/<n>.png
Writes  data/fea/metaharm/mae_fea/<video_id>.pkl   (torch.save of a [num_frames, 1024] tensor)

The 1024-d output matches `img_dim` in model/MFSVFND.py.
"""
import argparse
import time
from pathlib import Path
import re
import zipfile
import zlib
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, ViTMAEModel
import numpy as np
import cv2

def parse_args():
    ap = argparse.ArgumentParser()
    def_dataset = 'TL1'
    ap.add_argument('-frames_dir', type=str) #, default=f'/Users/molan/PycharmProjects/MEP-try-3/processed/{def_dataset}/keyframes_zip') #'data/metaharm/keyframes_subset')
    ap.add_argument('-out_dir', type=str) #, default=f'/Users/molan/PycharmProjects/MEP-try-3/processed/{def_dataset}/fae/mae_fea')
    ap.add_argument('--model', default='facebook/vit-mae-large')
    ap.add_argument('--pool', choices=['cls', 'mean'], default='cls',
                    help='cls token or mean of patch tokens as the frame feature')
    ap.add_argument('--overwrite', action='store_true', default=False)
    ap.add_argument('--zip_frames', action='store_true', default=False)
    return ap.parse_args()

def frame_key(name):
    m = re.match(r'(\d+)', name)
    return int(m.group(1)) if m else name


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'

def _iter_frames(source: Path) -> list[np.ndarray]:
    """
    Yield frames (BGR ndarrays) of one video in name order. ``source`` is either a folder of images or a ``.zip``
    archive of images (see pack_frames.py), so one file open covers every frame of the video.
    """
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    res = []
    if source.suffix.lower() == ".zip":
        try:
            zf = zipfile.ZipFile(source)
        except zipfile.BadZipFile as e:
            print(f"Corrupt archive {source}: {e}")
            return res
        with zf:
            names = sorted(n for n in zf.namelist() if Path(n).suffix.lower() in _IMG_EXTS)
            for n in names:
                # img = Image.open(n).convert('RGB')
                try:
                    data = zf.read(n)
                except (zipfile.BadZipFile, zlib.error) as e:
                    print(f"Skipping corrupt frame {n} in {source.name}: {e}")
                    continue
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img is not None:
                    res.append(img)
                else: print(f"Failed to decode {n}")
    else:
        for p in sorted(p for p in source.iterdir() if p.suffix.lower() in _IMG_EXTS):
            try:
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img is not None:
                    res.append(img)
            except cv2.error:
                print(f"Failed to open frame {p} in {source.name}. Skipping this frame.")
                continue
    return res

def main(
        frames_dir: str | Path,
        out_dir: str | Path,
        model: str,
        overwrite: bool = False,
        pool: str = 'cls',
        zip_frames: bool = True,
):

    frames_dir = Path(frames_dir)
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frame folder {frames_dir} does not exist.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    start_time = time.time()

    processor = AutoImageProcessor.from_pretrained(model)
    # mask_ratio=0 -> encode all patches (no random masking at inference)
    model = ViTMAEModel.from_pretrained(model, mask_ratio=0.0).to(device).eval()

    if zip_frames: tasks = list(frames_dir.glob('*.zip'))
    else: tasks = [f for f in frames_dir.iterdir() if f.is_dir()]

    vids = tasks #sorted(d.name for d in frames_dir.iterdir() if d.is_dir() and d.name in tasks)
    model_loaded_time = time.time()

    for vid in tqdm(vids):
        out_path = out_dir / (vid.stem + '.pkl')
        if out_path.exists() and not overwrite:
            continue
        images = _iter_frames(vid)
        if images == []:
            tqdm.write(f'skip {vid}: no frames')
            continue
        # images = [Image.open(vdir / f).convert('RGB') for f in files]
        inputs = processor(images=images, return_tensors='pt').to(device)
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state  # [T, 1 + num_patches, 1024]
        feats = hidden[:, 0] if pool == 'cls' else hidden[:, 1:].mean(dim=1)
        torch.save(feats.float().cpu(), out_path)


    end_time = time.time()
    elapsed_time = end_time - start_time
    process_time = end_time - model_loaded_time
    print(f"Total running time: {elapsed_time:.3f} seconds")
    print(f"Processing time: {process_time:.3f} seconds")

if __name__ == '__main__':
    args = parse_args()
    main(**args.__dict__)
