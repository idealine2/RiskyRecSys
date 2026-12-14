# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - retrieve/fea_extract/make_front_back_img.py
"""Split each extracted frame into a foreground and a background image with RMBG-1.4.

    python prepare/segment_front_back.py --data-dir data/HateMM

Reads  <data-dir>/frames_32/<vid>/frame_000.jpg ...
Writes <data-dir>/frames_32_front/<vid>/... and <data-dir>/frames_32_back/<vid>/...
(the segmented-out part is filled with white). Existing outputs are skipped.
Feed the result to prepare/extract_front_back_features.py.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import normalize
from tqdm import tqdm
from transformers import AutoModelForImageSegmentation

MODEL_INPUT_SIZE = [1024, 1024]


def preprocess_image(im: np.ndarray) -> torch.Tensor:
    im_tensor = torch.tensor(im, dtype=torch.float32).permute(2, 0, 1)
    im_tensor = F.interpolate(im_tensor.unsqueeze(0), size=MODEL_INPUT_SIZE, mode='bilinear')
    return normalize(im_tensor / 255.0, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0])


def postprocess_mask(result: torch.Tensor, im_size: tuple) -> np.ndarray:
    result = torch.squeeze(F.interpolate(result, size=im_size, mode='bilinear'), 0)
    result = (result - result.min()) / (result.max() - result.min())
    return np.squeeze((result * 255).permute(1, 2, 0).cpu().data.numpy().astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'HateMM')
    ap.add_argument('--num-frames', type=int, default=16,
                    help='frames per video to segment. The original run used 16 even though 32 are extracted; '
                         'the remaining frames then count as black when features are extracted.')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = AutoModelForImageSegmentation.from_pretrained('briaai/RMBG-1.4', trust_remote_code=True).to(device)

    input_dir = args.data_dir / 'frames_32'
    front_dir, back_dir = args.data_dir / 'frames_32_front', args.data_dir / 'frames_32_back'
    for video in tqdm([d for d in sorted(input_dir.iterdir()) if d.is_dir()], desc='videos'):
        (front_dir / video.name).mkdir(parents=True, exist_ok=True)
        (back_dir / video.name).mkdir(parents=True, exist_ok=True)
        for i in range(args.num_frames):
            name = f'frame_{i:03d}.jpg'
            src, front_out, back_out = video / name, front_dir / video.name / name, back_dir / video.name / name
            if (front_out.exists() and back_out.exists()) or not src.exists():
                continue
            orig = Image.open(src).convert('RGB')
            with torch.no_grad():
                result = model(preprocess_image(np.array(orig)).to(device))
            mask = Image.fromarray(postprocess_mask(result[0][0], (orig.height, orig.width)))
            white = Image.new('RGB', orig.size, (255, 255, 255))
            Image.composite(orig, white, mask).save(front_out, 'JPEG')
            Image.composite(orig, white, Image.fromarray(255 - np.array(mask))).save(back_out, 'JPEG')


if __name__ == '__main__':
    main()
