# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - retrieve/fea_extract/extract_frame_front_back_feature.py
"""ViT [CLS] features of the foreground / background frames from prepare/segment_front_back.py.

    python prepare/extract_front_back_features.py --data-dir data/HateMM

Writes <data-dir>/fea/fea_frames_32_{front,back}_google-vit-base-16-224.pt, {vid: (32, 768)}.
Missing frames are replaced by a black image.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

NUM_FRAMES = 32
MODEL_ID = 'google/vit-base-patch16-224'


class FramesDataset(Dataset):
    def __init__(self, vids: list[str], frames_dir: Path):
        self.vids, self.frames_dir = vids, frames_dir

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, idx):
        vid = self.vids[idx]
        frames = []
        for i in range(NUM_FRAMES):
            path = self.frames_dir / vid / f'frame_{i:03d}.jpg'
            frames.append(Image.open(path).convert('RGB') if path.exists() else Image.new('RGB', (224, 224), color='black'))
        return vid, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'HateMM')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-workers', type=int, default=8)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    vids = [line.strip() for line in open(args.data_dir / 'vids.csv') if line.strip()]

    def collate(batch):
        names, all_frames = zip(*batch)
        return names, processor(images=[f for frames in all_frames for f in frames], return_tensors='pt')

    for part in ('front', 'back'):
        frames_dir = args.data_dir / f'frames_{NUM_FRAMES}_{part}'
        loader = DataLoader(FramesDataset(vids, frames_dir), batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.num_workers)
        features = {}
        with torch.no_grad():
            for names, pixels in tqdm(loader, desc=part):
                hidden = model(**{k: v.to(device) for k, v in pixels.items()}).last_hidden_state
                hidden = hidden.view(len(names), NUM_FRAMES, -1, hidden.size(-1))
                for i, vid in enumerate(names):
                    features[vid] = hidden[i][:, 0, :].detach().cpu()  # CLS token per frame
        out = args.data_dir / 'fea' / f'fea_frames_{NUM_FRAMES}_{part}_google-vit-base-16-224.pt'
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, out)


if __name__ == '__main__':
    main()
