# Original code - Copyright (c) 2025 Jian Lang (MoRE, https://github.com/Jian-Lang/MoRE)
# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - src/model/MoRE/data/HateMM_MoRE.py
#   - src/model/Base/data/HateMM_base.py
"""HateMM dataset for MoRE: precomputed features plus the retrieved neighbours of each video.

Expects <data_dir> (default data/HateMM) to contain:
    HateMM_annotation.csv             video_file_name, label ("Hate" / "Non Hate")
    vids/{train,valid,test}.csv       one video id per line
    fea/fea_audio_mfcc.pt, fea/fea_transcript_bert-base-multilingual-cased.pt,
    fea/fea_frames_32_google-vit-base-16-224.pt
    retrieval/all_modal.jsonl         from prepare/build_retrieval.py
"""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

FEATURE_FILES = {
    'audio': 'fea_audio_mfcc.pt',
    'text': 'fea_transcript_bert-base-multilingual-cased.pt',
    'vision': 'fea_frames_32_google-vit-base-16-224.pt',
}


class HateMMDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str, num_pos: int = 30, num_neg: int = 90):
        data_dir = Path(data_dir)
        fea = data_dir / 'fea'
        annotation = pd.read_csv(data_dir / 'HateMM_annotation.csv')
        annotation['vid'] = annotation['video_file_name'].str.split('.').str[0]
        annotation['label'] = annotation['label'].map({'Hate': 1, 'Non Hate': 0})
        vids = pd.read_csv(data_dir / 'vids' / f'{split}.csv', header=None)[0].tolist()
        self.data = annotation[annotation['vid'].isin(vids)].reset_index(drop=True)

        self.audio = torch.load(fea / FEATURE_FILES['audio'], weights_only=True)
        self.text = torch.load(fea / FEATURE_FILES['text'], weights_only=True)
        self.vision = torch.load(fea / FEATURE_FILES['vision'], weights_only=True)

        # Each video's nearest neighbours per class. Index 0 holds label-0 (non-hate) videos and
        # index 1 label-1 (hate) videos; the model's "pos"/"neg" inputs are these two lists in order.
        retrieval = pd.read_json(data_dir / 'retrieval' / 'all_modal.jsonl', lines=True, dtype={'vid': str})
        self.neighbours = {
            row['vid']: (row['similarities'][0]['vid'][:num_pos], row['similarities'][1]['vid'][:num_neg])
            for _, row in retrieval.iterrows()
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        vid = item['vid']
        pos, neg = self.neighbours[vid]
        return {
            'vid': vid,
            'label': torch.tensor(item['label']),
            'text_fea': self.text[vid],
            'vision_fea': self.vision[vid],
            'audio_fea': self.audio[vid],
            'text_sim_pos_fea': torch.stack([self.text[k] for k in pos]),
            'text_sim_neg_fea': torch.stack([self.text[k] for k in neg]),
            'vision_sim_pos_fea': torch.stack([self.vision[k] for k in pos]),
            'vision_sim_neg_fea': torch.stack([self.vision[k] for k in neg]),
            'audio_sim_pos_fea': torch.stack([self.audio[k] for k in pos]),
            'audio_sim_neg_fea': torch.stack([self.audio[k] for k in neg]),
        }


def collate(batch: list[dict]) -> dict:
    out = {'vids': [item['vid'] for item in batch]}
    for key in batch[0]:
        if key != 'vid':
            out[key] = torch.stack([item[key] for item in batch])
    return out
