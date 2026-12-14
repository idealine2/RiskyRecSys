import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# `model` / `utils` are the packages next to this script (they import each other as top-level modules).
from model.MFSVFND import MFSVFNDModel  # noqa: E402
from utils.tools import *  # noqa: E402
from utils.dataloader import _text, load_frame_features, fakett_collate_fn  # noqa: E402

MAX_TOKENS = 512
MAE_DIM = 1024      # ViT-L MAE CLS
HUBERT_DIM = 1024   # HuBERT-large
_warned_missing = set()


def warn_missing_feature(kind, vid):
    """Warn once per (feature, video) so a long inference run doesn't repeat it every epoch / worker batch."""
    if (kind, vid) not in _warned_missing:
        _warned_missing.add((kind, vid))
        print(f"WARNING: {kind} features missing for video {vid}; using zero-filled features.")


def save_result(dst_file, results: dict):
    new_res = pd.DataFrame.from_dict(results).set_index("vid") #, orient='index')
    if not Path(dst_file).exists():
        new_res.to_csv(dst_file)
    else:
        existing = pd.read_csv(dst_file, index_col="vid")
        combined = pd.concat([existing, new_res], axis=0)
        combined.to_csv(dst_file)

text_encoder = 'multilingual'
if text_encoder == 'multilingual':
    text_model = pretrain_bert_multi_cased_model()
    text_token = pretrain_bert_multi_cased_token()
elif text_encoder =='base':
    text_model = pretrain_bert_uncased_model()
    text_token = pretrain_bert_uncased_token()
else:
    raise ValueError('language model not supported.')

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def get_args():
    ag = argparse.ArgumentParser(description="Run the MF-SVFND model (codebase class) on MicroLens-100k")
    ag.add_argument('frame_fea', type=str, help="dir with <vid>.pkl MAE keyframe features (and the videos)")
    ag.add_argument('transcript_file', type=str)
    ag.add_argument('ocr_file', type=str)
    ag.add_argument('hubert_dir', type=str, help="dir with <vid>.npy HuBERT features (see src/feature_extraction/audio_mfsvfnd_hubert_extract.py)")
    ag.add_argument('--model_ckp', type=str, default='mfsvfnd/ckp/best_epoch9_0.7885.pth')
    ag.add_argument('--datamode', type=str, default='transcript+ocr', choices=['transcript+ocr', 'ocr', 'transcript'])
    ag.add_argument('--batch_size', type=int, default=16)
    ag.add_argument('--num_workers', type=int, default=4)
    ag.add_argument('--output_file', type=str, default=None)
    return ag.parse_args()


def _key(vid):
    return str(int(vid))


class MicroLensDataset(Dataset):
    """MFSVFNDDataset (codebase utils/dataloader.py) adapted for unlabelled MicroLens-100k videos."""

    def __init__(self, vids, transcript_file, ocr_file, mae_dir, hubert_dir, tokenizer, datamode='transcript+ocr'):
        self.vid = list(vids)
        self.tokenizer = tokenizer
        self.datamode = datamode
        self.maefeapath = Path(mae_dir)
        self.hubert_path = Path(hubert_dir)

        # same layout as the FakeTT branch: one row per video with `description` (= transcript) and `recognize_ocr`
        transcript_df = pd.read_json(transcript_file, orient='records', lines=True, dtype=str)[["vid", "transcript"]]
        ocr_df = pd.read_json(ocr_file, orient='records', lines=True, dtype=str)[["vid", "ocr"]]
        keys = pd.DataFrame({"video_id": self.vid, "vid": [_key(v) for v in self.vid]})
        for df in (transcript_df, ocr_df):
            df["vid"] = df["vid"].map(_key)
        self.data = (keys.merge(transcript_df, how="left", on="vid").merge(ocr_df, how="left", on="vid")
                     .drop(columns=["vid"])
                     .rename(columns={"transcript": "description", "ocr": "recognize_ocr"}))

    def __len__(self):
        return len(self.data)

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

        title_tokens = self.tokenizer(self._build_text(item), max_length=MAX_TOKENS,
                                      padding='max_length', truncation=True)
        frame_path = os.path.join(self.maefeapath, vid + '.pkl')
        if os.path.exists(frame_path):
            frames = load_frame_features(frame_path)
        else:
            warn_missing_feature('MAE', vid)
            frames = torch.zeros(1, MAE_DIM)
        audio_item_path = self.hubert_path / ( vid + '.npy' )
        if audio_item_path.exists():
            audio_fea = torch.Tensor(np.load(audio_item_path))
        else:
            warn_missing_feature('HuBERT', vid)
            audio_fea = torch.zeros(1, HUBERT_DIM)

        return {
            'vid': vid,
            'label': torch.tensor(0),  # unused; fakett_collate_fn expects it
            'title_inputid': torch.LongTensor(title_tokens['input_ids']),
            'title_mask': torch.LongTensor(title_tokens['attention_mask']),
            'audio_fea': audio_fea,
            'frames': frames,
        }


def collate(batch):
    out = fakett_collate_fn(batch)  # pads frames to 111 and audio to 103
    out['vid'] = [item['vid'] for item in batch]
    return out


def build_model(ckp, device):
    model = MFSVFNDModel(fea_dim=128, dropout=0.1, text_model=text_model)
    state = torch.load(ckp, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
    if missing:
        print(f"WARNING: {len(missing)} params not in checkpoint (left at random init): {missing}")
    return model.to(device).eval()


@torch.no_grad()
def main():
    args = get_args()
    output_file = 'mf_svfnd_scores_MicroLens-100k.csv' if args.output_file is None else args.output_file

    tasks = sorted(i.stem for i in Path(args.frame_fea).glob('*.pkl'))
    if Path(output_file).exists():
        videos = pd.read_csv(output_file, index_col="vid").index.to_list()
        tasks = [t for t in tasks if t not in videos]


    device = select_device()
    model = build_model(args.model_ckp, device)
    dataset = MicroLensDataset(tasks, args.transcript_file, args.ocr_file, args.frame_fea, args.hubert_dir,
                               text_token, args.datamode)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=collate)

    scores = {
        "vid": [],
        "M": []
    }
    i = 0
    for batch in tqdm(loader):
        logits = model(
            title_inputid=batch["title_inputid"].to(device), title_mask=batch["title_mask"].to(device),
            frames=batch["frames"].to(device), audio_feas=batch["audio_feas"].to(device),
        )
        scores["vid"].extend(batch["vid"])
        scores["M"].extend(F.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        i += 1
        if i == 20:
            save_result(output_file, scores)
            scores = { "vid": [], "M": [] }
            i = 0

    save_result(output_file, scores)


if __name__ == "__main__":
    main()
