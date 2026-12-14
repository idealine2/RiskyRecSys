import os
import time
from pathlib import Path
import argparse
import librosa
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def extract_audio_features(audio_dir, output_file, n_mfcc=128):
    class MyDataset(Dataset):
        def __init__(self, audio_dir):
            self.audio_dir = Path(audio_dir)
            self.vids = [f.stem for f in self.audio_dir.glob("*.wav")]

        def __len__(self):
            return len(self.vids)

        def __getitem__(self, index):
            vid = self.vids[index]
            audio_file = self.audio_dir / f"{vid}.wav"
            return vid, audio_file

    def customed_collate_fn(batch):
        vids, audio_files = zip(*batch)
        return vids, audio_files

    save_dict = {}

    dataloader = DataLoader(
        MyDataset(audio_dir), batch_size=1, collate_fn=customed_collate_fn, num_workers=0, shuffle=False
    )
    start_time = time.time()
    for batch in tqdm(dataloader):
        with torch.no_grad():
            vids, audio_files = batch
            vid, audio_file = vids[0], audio_files[0]
            if not os.path.exists(audio_file):
                pooler_output = torch.zeros(n_mfcc)
            else:
                y, sr = librosa.load(audio_file, sr=None)
                mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
                mfccs = mfccs.T
                mfccs = torch.tensor(mfccs).mean(dim=0)
                pooler_output = mfccs
            save_dict[vid] = pooler_output
    end_time = time.time()
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    torch.save(save_dict, output_file)
    return start_time, end_time

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-audio_dir", type=str)
    ap.add_argument("-output_dir", type=str)
    return ap.parse_args()


if __name__ == "__main__":
    args = get_args()
    output_file = args.output_dir + "/fea_audio_mfcc.pt"

    start, end = extract_audio_features(args.audio_dir, output_file)
    print(f"Total runnind time: {end-start}")