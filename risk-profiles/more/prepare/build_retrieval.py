# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - retrieve/merge_feature.py
#   - retrieve/make_retrieval_result.py

"""Build the retrieval index MoRE trains on: for every HateMM video, its nearest non-hate and hate
neighbours among the train+valid videos (never itself).

    python prepare/build_retrieval.py --data-dir data/HateMM

Inputs in <data-dir>/fea (see the extraction scripts in this folder and in ../preprocessing):
    fea_ocr_bert-base-multilingual-cased.pt              prepare/extract_text_features.py --field ocr
    fea_frames_32_{back,front}_google-vit-base-16-224.pt prepare/segment_front_back.py + extract_front_back_features.py
    fea_frames_32_google-vit-base-16-224.pt, fea_audio_mfcc.pt, fea_transcript_bert-base-multilingual-cased.pt
plus <data-dir>/vids.csv (all videos), vids/{train,valid,test}.csv and label.jsonl.

Writes fea_{text,vision,audio}_modal_retrieval.pt (the vision/audio ones are also the knowledge bank
for predict.py) and retrieval/all_modal.jsonl.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from tqdm import tqdm

MTYPE = 'multilingual-cased'
LABEL_MAP = {'Non Hate': 0, 'Hate': 1}


def _pooled(fea: dict, vid: str) -> torch.Tensor:
    x = fea[vid]
    return x.mean(dim=0) if x.dim() == 2 else x


def merge_features(data_dir: Path) -> None:
    """Concatenate per-modality features into one vector per video.

    text   = OCR BERT
    vision = [back | front | full] frame ViT features, mean-pooled over frames (3 x 768)
    audio  = [MFCC | transcript BERT] (128 + 768)
    """
    fea = data_dir / 'fea'
    load = lambda name: torch.load(fea / name, weights_only=True)
    groups = {
        'text': [load(f'fea_ocr_bert-base-{MTYPE}.pt')],
        'vision': [load('fea_frames_32_back_google-vit-base-16-224.pt'),
                   load('fea_frames_32_front_google-vit-base-16-224.pt'),
                   load('fea_frames_32_google-vit-base-16-224.pt')],
        'audio': [load('fea_audio_mfcc.pt'), load(f'fea_transcript_bert-base-{MTYPE}.pt')],
    }
    vids = pd.read_csv(data_dir / 'vids.csv', header=None)[0].tolist()
    merged = {name: {vid: torch.cat([_pooled(f, vid) for f in feas]) for vid in tqdm(vids, desc=name)}
              for name, feas in groups.items()}
    for name, fea_dict in merged.items():
        torch.save(fea_dict, fea / f'fea_{name}_modal_retrieval.pt')


def compute_combined_similarities(query_ids, base_ids, features, labels, topk=100, batch_size=100):
    """For each query: top-k label-0 and label-1 base videos by summed per-modality cosine similarity."""
    base_index = {vid: i for i, vid in enumerate(base_ids)}
    query_vectors = {m: np.array([f[v] for v in query_ids]) for m, f in features.items()}
    base_vectors = {m: np.array([f[v] for v in base_ids]) for m, f in features.items()}

    results = []
    for i in tqdm(range(0, len(query_ids), batch_size)):
        batch_ids = query_ids[i:i + batch_size]
        combined = sum(1 - cdist(query_vectors[m][i:i + batch_size], base_vectors[m], metric='cosine') for m in features)
        for query_id, sim in zip(batch_ids, combined):
            if query_id in base_index:
                sim[base_index[query_id]] = -np.inf  # ignore itself
            by_label = {0: [], 1: []}
            for idx, similarity in sorted(enumerate(sim), key=lambda x: x[1], reverse=True):
                base_id = base_ids[idx]
                label = labels.get(base_id, -1)
                if label in by_label and len(by_label[label]) < topk:
                    by_label[label].append((base_id, float(similarity)))
                if all(len(v) >= topk for v in by_label.values()):
                    break
            results.append({
                'vid': query_id,
                'similarities': [{'vid': [v for v, _ in by_label[l]], 'sim': [s for _, s in by_label[l]]} for l in (0, 1)],
            })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'HateMM')
    ap.add_argument('--topk', type=int, default=100)
    args = ap.parse_args()
    data_dir = args.data_dir

    merge_features(data_dir)

    features = {}
    for modality in ('audio', 'vision', 'text'):
        fea = torch.load(data_dir / 'fea' / f'fea_{modality}_modal_retrieval.pt', weights_only=True)
        features[modality] = {vid: _pooled(fea, vid).numpy() for vid in fea}
    common = set.intersection(*(set(f) for f in features.values()))

    split = lambda s: pd.read_csv(data_dir / 'vids' / f'{s}.csv', header=None)[0].tolist()
    train_valid = list(set(split('train') + split('valid')))
    all_vids = list(set(train_valid + split('test')))
    query_ids = [v for v in all_vids if v in common]
    base_ids = [v for v in train_valid if v in common]
    print(f'{len(query_ids)} query videos, {len(base_ids)} base videos')

    labels = pd.read_json(data_dir / 'label.jsonl', lines=True).set_index('vid')['label'].map(LABEL_MAP).to_dict()
    result = compute_combined_similarities(query_ids, base_ids, features, labels, topk=args.topk)

    out = data_dir / 'retrieval' / 'all_modal.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for item in result:
            f.write(json.dumps(item) + '\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
