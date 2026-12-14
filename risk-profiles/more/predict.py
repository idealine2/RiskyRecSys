# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - src/predict.py
#   - src/utils/core_utils.py (device, model loading)
"""Label-free inference: score an unlabelled dataset with a trained MoRE.

    python predict.py --dataset-dir /path/to/MicroLens-100k
    python predict.py --dataset-dir /path/to/TL_1 --ckpt runs/<run> --out scores.csv

The dataset folder needs
    speech.jsonl                                    columns vid, transcript
    fea/fea_audio_mfcc.pt                           {vid: MFCC vector}
    fea/fea_frames_32_google-vit-base-16-224.pt     {vid: (32, 768) ViT CLS per frame}
        (or the same split into <name>batch_0.pt, <name>batch_1.pt, ...)
The BERT transcript feature is extracted (and cached in fea/) here. Videos missing any of
the three inputs are reported and skipped.

Neighbours are retrieved from the HateMM train+valid knowledge bank (data/HateMM); the new
dataset is never added to it. Retrieval deviates from prepare/build_retrieval.py in one way:
that script sums cosine similarity over OCR-text, front/back/full-frame and mfcc+transcript
features, and the OCR and front/back features need the raw videos. Here the similarity is the
sum over the two modalities that can be built from the available features: full-frame
(vision) and mfcc+transcript (audio).
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from model import MoRE

log = logging.getLogger("predict")
HERE = Path(__file__).resolve().parent

# numpy scalars appear in some of the saved feature files
torch.serialization.add_safe_globals([(getattr(np, "_core", None) or np.core).multiarray.scalar])

FRAMES = 'fea_frames_32_google-vit-base-16-224'
MFCC = 'fea_audio_mfcc.pt'
TRANSCRIPT = 'fea_transcript_bert-base-multilingual-cased.pt'  # BERT features of config.json's text_encoder
FULL_FRAME_SLICE = slice(1536, 2304)  # vision retrieval feature = [back | front | full]


def get_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_frames(fea_dir: Path) -> dict:
    single = fea_dir / (FRAMES + '.pt')
    if single.exists():
        return torch.load(single, weights_only=True)
    frames = {}
    for part in sorted(fea_dir.glob(FRAMES + 'batch_*.pt')):
        frames.update(torch.load(part, weights_only=True))
    if not frames:
        raise FileNotFoundError(f'no {FRAMES}.pt or {FRAMES}batch_*.pt in {fea_dir}')
    return frames


def extract_transcript_features(dataset_dir: Path, vids: list[str], text_encoder: str, device: str) -> dict:
    out_file = dataset_dir / 'fea' / TRANSCRIPT
    cache = torch.load(out_file, weights_only=False) if out_file.exists() else {}
    todo = [v for v in vids if v not in cache]
    if todo:
        log.info(f'Extracting transcript features for {len(todo)} videos')
        speech = pd.read_json(dataset_dir / 'speech.jsonl', lines=True, dtype={'vid': str})
        transcripts = dict(zip(speech['vid'], speech['transcript']))
        tokenizer = AutoTokenizer.from_pretrained(text_encoder)
        bert = AutoModel.from_pretrained(text_encoder).to(device).eval()
        for i in tqdm(range(0, len(todo), 64)):
            chunk = todo[i:i + 64]
            texts = [transcripts.get(v) or '' for v in chunk]
            inputs = tokenizer(texts, padding='max_length', truncation=True, max_length=512, return_tensors='pt').to(device)
            with torch.no_grad():
                cls = bert(**inputs)['last_hidden_state'][:, 0, :].cpu()
            cache.update(zip(chunk, cls))
        torch.save(cache, out_file)
    return cache


class Bank:
    """HateMM train+valid videos (features + labels) that neighbours are drawn from."""

    def __init__(self, bank_dir: Path, num_pos: int, num_neg: int):
        fea = bank_dir / 'fea'
        vids = pd.concat([pd.read_csv(bank_dir / f'vids/{s}.csv', header=None)[0] for s in ('train', 'valid')]).tolist()
        labels = pd.read_json(bank_dir / 'label.jsonl', lines=True).set_index('vid')['label'].map({'Non Hate': 0, 'Hate': 1})
        self.text = torch.load(fea / TRANSCRIPT, weights_only=True)
        self.frames = torch.load(fea / (FRAMES + '.pt'), weights_only=True)
        self.mfcc = torch.load(fea / MFCC, weights_only=True)
        vision = torch.load(fea / 'fea_vision_modal_retrieval.pt', weights_only=True)
        audio = torch.load(fea / 'fea_audio_modal_retrieval.pt', weights_only=True)
        self.vids = [v for v in dict.fromkeys(vids) if v in vision and v in audio and v in labels.index]
        self.vision = F.normalize(torch.stack([vision[v][FULL_FRAME_SLICE] for v in self.vids]), dim=-1)
        self.audio = F.normalize(torch.stack([audio[v] for v in self.vids]), dim=-1)
        self.labels = torch.tensor([labels[v] for v in self.vids])
        # Same convention as data.py: "pos" = nearest label-0 videos, "neg" = nearest label-1.
        self.num_pos, self.num_neg = num_pos, num_neg

    def neighbours(self, vision: torch.Tensor, audio: torch.Tensor):
        """vision (768,), audio (896,) query vectors -> (pos_vids, neg_vids)."""
        sim = self.vision @ F.normalize(vision, dim=-1) + self.audio @ F.normalize(audio, dim=-1)
        order = sim.argsort(descending=True)
        pos = order[self.labels[order] == 0][:self.num_pos]
        neg = order[self.labels[order] == 1][:self.num_neg]
        return [self.vids[i] for i in pos], [self.vids[i] for i in neg]


class InferenceDataset(Dataset):
    def __init__(self, vids, text, frames, mfcc, bank: Bank):
        self.vids, self.text, self.frames, self.mfcc, self.bank = vids, text, frames, mfcc, bank

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, idx):
        vid = self.vids[idx]
        text, frames, mfcc = self.text[vid], self.frames[vid], self.mfcc[vid]
        pos, neg = self.bank.neighbours(frames.mean(dim=0), torch.cat([mfcc, text]))
        b = self.bank
        return {
            'vid': vid,
            'text_fea': text,
            'vision_fea': frames,
            'audio_fea': mfcc,
            'text_sim_pos_fea': torch.stack([b.text[k] for k in pos]),
            'text_sim_neg_fea': torch.stack([b.text[k] for k in neg]),
            'vision_sim_pos_fea': torch.stack([b.frames[k] for k in pos]),
            'vision_sim_neg_fea': torch.stack([b.frames[k] for k in neg]),
            'audio_sim_pos_fea': torch.stack([b.mfcc[k] for k in pos]),
            'audio_sim_neg_fea': torch.stack([b.mfcc[k] for k in neg]),
        }


def collate(batch):
    out = {'vids': [item['vid'] for item in batch]}
    for key in batch[0]:
        if key != 'vid':
            out[key] = torch.stack([item[key] for item in batch])
    return out


def load_model(ckpt_dir: Path, device: str) -> tuple[MoRE, dict]:
    """ckpt_dir holds best_model.pth and the config.json written by train.py."""
    with open(ckpt_dir / 'config.json') as f:
        cfg = json.load(f)
    model = MoRE(cfg['fea_dim'], cfg['dropout'], cfg.get('num_head', 8), cfg['alpha'], cfg['delta'])
    model.load_state_dict(torch.load(ckpt_dir / 'best_model.pth', map_location='cpu'))
    return model.to(device).eval(), cfg


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    ap = argparse.ArgumentParser(description='Score an unlabelled dataset with MoRE')
    ap.add_argument('--dataset-dir', type=Path, required=True)
    ap.add_argument('--ckpt', type=Path, default=HERE / 'checkpoints' / 'hatemm',
                    help='folder with best_model.pth and config.json (a train.py run dir works)')
    ap.add_argument('--bank-dir', type=Path, default=HERE / 'data' / 'HateMM', help='HateMM knowledge bank')
    ap.add_argument('--out', type=Path, default=None, help='default: <dataset-dir>/predictions.csv')
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()

    out_path = args.out or args.dataset_dir / 'predictions.csv'
    device = get_device()
    log.info(f'Checkpoint: {args.ckpt}')
    model, cfg = load_model(args.ckpt, device)

    frames = load_frames(args.dataset_dir / 'fea')
    mfcc = torch.load(args.dataset_dir / 'fea' / MFCC, weights_only=True)
    speech = pd.read_json(args.dataset_dir / 'speech.jsonl', lines=True, dtype={'vid': str})
    has_transcript = set(speech['vid'])
    vids = [v for v in frames if v in mfcc and v in has_transcript]
    log.info(f'{len(vids)} of {len(frames)} videos with frame features have mfcc + transcript; '
             f'{len(frames) - len(vids)} skipped')
    text = extract_transcript_features(args.dataset_dir, vids, cfg['text_encoder'], device)

    bank = Bank(args.bank_dir, cfg['num_pos'], cfg['num_neg'])
    loader = DataLoader(InferenceDataset(vids, text, frames, mfcc, bank), batch_size=args.batch_size, collate_fn=collate)

    rows = []
    for batch in tqdm(loader):
        batch_vids = batch.pop('vids')
        out = model.predict({k: v.to(device) for k, v in batch.items()})
        rows.append(pd.DataFrame({
            'vid': batch_vids,
            'prob_hate': out['prob'].cpu().numpy(),
            'prob_hate_nh': out['prob_nh'].cpu().numpy(),
            'text_prob_hate': out['text_prob'].cpu().numpy(),
            'text_prob_hate_nh': out['text_prob_nh'].cpu().numpy(),
            'vision_prob_hate': out['vision_prob'].cpu().numpy(),
            'vision_prob_hate_nh': out['vision_prob_nh'].cpu().numpy(),
            'audio_prob_hate': out['audio_prob'].cpu().numpy(),
            'audio_prob_hate_nh': out['audio_prob_nh'].cpu().numpy(),
            'weight_text': out['weight'][:, 0].cpu().numpy(),
            'weight_vision': out['weight'][:, 1].cpu().numpy(),
            'weight_audio': out['weight'][:, 2].cpu().numpy(),
        }))
    pd.concat(rows).to_csv(out_path, index=False)
    log.info(f'Wrote {len(vids)} predictions to {out_path}')


if __name__ == '__main__':
    main()
