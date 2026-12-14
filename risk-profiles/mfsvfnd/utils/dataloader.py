"""FakeTT / FakeSV datasets for MF-SVFND (precomputed MAE frame and HuBERT audio features + BERT-tokenised text).

Files are looked up under a data root (see `dataset_config`), laid out as:

    <root>/data/FakeTT/data.json                       one JSON record per line: video_id, annotation (real / fake)
    <root>/data/FakeTT/data-split/{train,val,test}.txt one video id per line
    <root>/data/FakeTT/fea/mae_fea/<vid>.pkl           MAE keyframe features   (frames, 1024)
    <root>/data/FakeTT/fea/hubert/<vid>.npy            HuBERT features         (frames, 1024)
    <root>/processed/FakeTT/{transcripts,ocr}.jsonl    columns vid + transcript / ocr

    <root>/data/FakeSV/data_complete.json              annotation: 真 (real) / 假 (fake) / 辟谣 (debunked, dropped)
    <root>/data/FakeSV/data-split/{train,val,test}.txt
    <root>/data/FakeSV/fea_mae/<vid>.pkl, hubert/<vid>.npy, transcripts.jsonl, ocr.jsonl
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MAE_DIM = 1024      # ViT-L MAE CLS
HUBERT_DIM = 1024   # HuBERT-large
NUM_FRAMES = 111    # frame features are padded / subsampled to this length per video
NUM_AUDIO_FRAMES = 103

# source id of each dataset, carried through the batch so metrics can be reported per dataset
SOURCE_IDS = {'FakeTT': 0, 'FakeSV': 1}
_warned_missing = set()


def dataset_config(root: str | Path, dataset: str) -> dict:
    root = Path(root)
    if dataset == 'FakeTT':
        return {
            'json': root / 'data/FakeTT/data.json',
            'split_dir': root / 'data/FakeTT/data-split',
            'mae_fea': root / 'data/FakeTT/fea/mae_fea',
            'hubert': root / 'data/FakeTT/fea/hubert',
            'transcript': root / 'processed/FakeTT/transcripts.jsonl',
            'ocr': root / 'processed/FakeTT/ocr.jsonl',
        }
    if dataset == 'FakeSV':
        return {
            'json': root / 'data/FakeSV/data_complete.json',
            'split_dir': root / 'data/FakeSV/data-split',
            'mae_fea': root / 'data/FakeSV/fea_mae',
            'hubert': root / 'data/FakeSV/hubert',
            'transcript': root / 'data/FakeSV/transcripts.jsonl',
            'ocr': root / 'data/FakeSV/ocr.jsonl',
        }
    raise ValueError(f"Unknown dataset '{dataset}', expected one of {list(SOURCE_IDS)}")


def warn_missing_feature(kind, vid):
    """Warn once per (feature, video) so a long run doesn't repeat it every epoch / worker batch."""
    if (kind, vid) not in _warned_missing:
        _warned_missing.add((kind, vid))
        print(f"WARNING: {kind} features missing for video {vid}; using zero-filled features.")


def _text(item, key):
    value = item[key]
    return value if isinstance(value, str) else ''


class MFSVFNDDataset(Dataset):
    def __init__(self, split_file, token, dataset, root, datamode='transcript+ocr'):
        """split_file: 'train.txt' / 'val.txt' / 'test.txt'. datamode: transcript+ocr, ocr or transcript."""
        cfg = dataset_config(root, dataset)
        self.dataset = dataset
        self.tokenizer = token
        self.datamode = datamode
        self.maefeapath = cfg['mae_fea']
        self.hubert_path = cfg['hubert']

        data = pd.read_json(cfg['json'], orient='records', dtype=False, lines=True)
        if dataset == 'FakeSV':
            # keep only real (真) / fake (假); the debunking class (辟谣) is dropped, as in the original protocol
            data = data[data['annotation'].isin(['真', '假'])].copy()
            data['annotation'] = data['annotation'].map({'真': 'real', '假': 'fake'})
        data = data[["video_id", "annotation"]]
        # same transcript / OCR jsonl format ({"vid", "transcript"} / {"vid", "ocr"}) for both datasets
        transcript_df = pd.read_json(cfg['transcript'], orient='records', lines=True, dtype=str)[["vid", "transcript"]]
        ocr_df = pd.read_json(cfg['ocr'], orient='records', lines=True, dtype=str)[["vid", "ocr"]]
        data = data.merge(transcript_df, how="left", left_on="video_id", right_on="vid").drop(columns=["vid"])
        data = data.merge(ocr_df, how="left", left_on="video_id", right_on="vid").drop(columns=["vid"])
        data = data.rename(columns={"transcript": "description", "ocr": "recognize_ocr"})

        with open(cfg['split_dir'] / split_file, "r") as fr:
            vids = list(dict.fromkeys(line.strip() for line in fr if line.strip()))

        self.data = data[data.video_id.isin(vids)].copy()
        self.data['video_id'] = self.data['video_id'].astype('category').cat.set_categories(vids)
        self.data = self.data.sort_values('video_id').reset_index()

    def __len__(self):
        return self.data.shape[0]

    def _build_text(self, item):
        if self.datamode == 'transcript+ocr':
            return _text(item, 'description') + ' ' + _text(item, 'recognize_ocr')
        elif self.datamode == 'ocr':
            return _text(item, 'recognize_ocr')
        elif self.datamode == 'transcript':
            return _text(item, 'description')
        raise ValueError(f"Datamode unknown: {self.datamode}")

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        vid = item['video_id']

        label = torch.tensor(0 if item['annotation'] == 'real' else 1)

        title_tokens = self.tokenizer(self._build_text(item), max_length=512, padding='max_length', truncation=True)

        # A missing feature file is replaced by a single all-zero frame (the collate fn zero-pads it to the
        # fixed length), so videos with a failed extraction can still be used. Not what the model trained on.
        frame_path = os.path.join(self.maefeapath, vid + '.pkl')
        if os.path.exists(frame_path):
            frames = load_frame_features(frame_path)
        else:
            warn_missing_feature('MAE', vid)
            frames = torch.zeros(1, MAE_DIM)

        audio_item_path = self.hubert_path / (vid + '.npy')
        if audio_item_path.exists():
            audio_fea = torch.Tensor(np.load(audio_item_path))
        else:
            warn_missing_feature('HuBERT', vid)
            audio_fea = torch.zeros(1, HUBERT_DIM)

        return {
            'label': label,
            'title_inputid': torch.LongTensor(title_tokens['input_ids']),
            'title_mask': torch.LongTensor(title_tokens['attention_mask']),
            'audio_fea': audio_fea,
            'frames': frames,
            'source': torch.tensor(SOURCE_IDS[self.dataset]),
        }


def load_frame_features(path):
    """Load a torch.save'd frame-feature file as a float [num_frames, dim] tensor."""
    with open(path, 'rb') as f:
        frames = torch.load(f, map_location='cpu')
    frames = torch.as_tensor(frames).float()
    if frames.dim() == 1:  # single frame stored as [dim]
        frames = frames.unsqueeze(0)
    return frames


def pad_frame_sequence_fakett(seq_len, lst):
    """Pad (zeros) or uniformly subsample every [n, dim] sequence to seq_len. Returns (features, mask)."""
    attention_masks = []
    result = []
    for video in lst:
        video = torch.FloatTensor(video.reshape(-1, video.shape[-1]))  # (n, dim); squeeze() would turn a 1-frame video into (dim,)
        ori_len = video.shape[0]
        if ori_len >= seq_len:
            gap = ori_len // seq_len
            video = video[::gap][:seq_len]
            mask = np.ones((seq_len))
        else:
            video = torch.cat((video, torch.zeros([seq_len - ori_len, video.shape[1]], dtype=torch.float)), dim=0)
            mask = np.append(np.ones(ori_len), np.zeros(seq_len - ori_len))
        result.append(video)
        attention_masks.append(torch.IntTensor(mask))
    return torch.stack(result), torch.stack(attention_masks)


def fakett_collate_fn(batch):
    frames, frames_masks = pad_frame_sequence_fakett(NUM_FRAMES, [item['frames'] for item in batch])
    audio_feas, audiofeas_masks = pad_frame_sequence_fakett(NUM_AUDIO_FRAMES, [item['audio_fea'] for item in batch])

    out = {
        'label': torch.stack([item['label'] for item in batch]),
        'title_inputid': torch.stack([item['title_inputid'] for item in batch]),
        'title_mask': torch.stack([item['title_mask'] for item in batch]),
        'audio_feas': audio_feas,
        'audiofeas_masks': audiofeas_masks,
        'frames': frames,
        'frames_masks': frames_masks,
    }
    if 'source' in batch[0]:  # absent for unlabelled inference datasets
        out['source'] = torch.stack([item['source'] for item in batch])
    return out
