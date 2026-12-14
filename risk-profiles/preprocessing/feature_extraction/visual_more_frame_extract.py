import io
import os
import time
import zipfile
from pathlib import Path
import argparse

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoImageProcessor

"""
Original code from MoRE repository, altered for pipeline
Source: https://github.com/Jian-Lang/MoRE/blob/master/preprocess/fea_extract/extract_frame_feature.py
"""
NUM_FRAMES = 32
MODEL_ID = "google/vit-base-patch16-224"

class MyDataset(Dataset):
    def __init__(self, frames_dir, zip_files: bool = True):
        self.frame_dir = Path(frames_dir)
        self.zip_files = zip_files
        if zip_files:
            self.vids = [f.stem for f in self.frame_dir.glob('*.zip')]
            pass
        else:
            self.vids = [f.name for f in self.frame_dir.iterdir() if f.is_dir()]

    def __len__(self):
        return len(self.vids)

    def collect_frames(self, frame_path):
        if frame_path.exists():
            frame = Image.open(frame_path).convert("RGB")
            return frame
        else:
            return Image.new("RGB", (224, 224), color="black")

    @staticmethod
    def _sample_indices(total_frames):
        if total_frames == 0:
            return [0] * NUM_FRAMES
        step = total_frames / NUM_FRAMES
        return [min(int(i * step), total_frames - 1) for i in range(NUM_FRAMES)]

    def _load_from_zip(self, vid):
        # Opened per call so each DataLoader worker has its own file handle
        with zipfile.ZipFile(self.frame_dir / f"{vid}.zip") as zf:
            # Map frame filename -> archive member (frames may sit in a subfolder)
            members = {
                Path(n).name: n for n in zf.namelist()
                if n.lower().endswith(".jpg") and not Path(n).name.startswith(".")
            }
            indices = self._sample_indices(len(members))
            frames = []
            for i in indices:
                name = members.get(f"frame_{i:06d}.jpg")
                if name is None:
                    frames.append(Image.new("RGB", (224, 224), color="black"))
                else:
                    with zf.open(name) as f:
                        frames.append(Image.open(io.BytesIO(f.read())).convert("RGB"))
        return frames

    def __getitem__(self, idx):
        vid = self.vids[idx]
        if self.zip_files:
            return vid, self._load_from_zip(vid)
        vid_dir = self.frame_dir / vid
        indices = self._sample_indices(len(list(vid_dir.glob("*.jpg"))))
        frames = [self.collect_frames(vid_dir / f"frame_{i:06d}.jpg") for i in indices]
        return vid, frames

def collate_fn(batch):
    vids, all_frames = zip(*batch)
    all_frames = [frame for frames in all_frames for frame in frames]
    processed_frames = processor(images=all_frames, return_tensors="pt")
    return vids, processed_frames

def extract_frame_features(frames_dir, output_file, model, processor, b_size, device = "cuda"):
    dataset = MyDataset(frames_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=8)
    features = {}

    model = model.to(device)

    counter = 0
    batch_no = 0

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with torch.no_grad():
        start_time = time.time()
        for vids, processed_frames in tqdm(dataloader):
            bs = len(vids)
            inputs = {k: v.to(device) for k, v in processed_frames.items()}
            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            hidden_stats = last_hidden_state.view(bs, NUM_FRAMES, -1, last_hidden_state.size(-1))
            for i, vid in enumerate(vids):
                features[vid] = hidden_stats[i][:, 0, :].detach().cpu()
            counter += 1
            if counter >= b_size:
                torch.save(features, output_file + f"batch_{batch_no}.pt") 
                batch_no += 1
                counter = 0
                features = {}
    end_time = time.time()
    torch.save(features, output_file + f"batch_{batch_no}.pt")

    return start_time, end_time

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-frames_dir", type=str)
    ap.add_argument("-out_dir", type=str)
    ap.add_argument("-model", type=str)
    ap.add_argument("--batch_size", type=int, default=1000)
    return ap.parse_args()

if __name__ == "__main__":
    args = get_args()
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, output_hidden_states=True)
    # processed_dir = Path(__file__).parent.parent.parent / "processed" / "TL2"
    output_file =  args.out_dir + f"/fea_frames_{NUM_FRAMES}_google-vit-base-16-224"

    start, end = extract_frame_features(
        args.frames_dir,
        output_file,
        model,
        processor,
        args.batch_size,
        "cuda" if torch.cuda.is_available() else "cpu" # TODO - select device
    )
    print(f"Total running time: {end - start} seconds")