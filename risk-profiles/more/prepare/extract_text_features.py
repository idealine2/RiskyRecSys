# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - preprocess/fea_extract/extract_text_transcript_feature.py
#   - preprocess/fea_extract/extract_text_ocr_feature.py
"""BERT [CLS] features of transcripts or OCR text, one 768-d vector per video.

    python prepare/extract_text_features.py --field transcript   # -> fea/fea_transcript_bert-base-multilingual-cased.pt
    python prepare/extract_text_features.py --field ocr          # -> fea/fea_ocr_bert-base-multilingual-cased.pt

Reads <data-dir>/speech.jsonl (columns vid, transcript) or <data-dir>/ocr.jsonl (columns vid, ocr).
With --all-text-vids every video in the text file is encoded; otherwise only those listed in
<data-dir>/vids.csv. Videos without text get the encoding of an empty string.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

FILES = {'transcript': 'speech.jsonl', 'ocr': 'ocr.jsonl'}
MODEL_ID = 'google-bert/bert-base-multilingual-cased'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data' / 'HateMM')
    ap.add_argument('--field', choices=FILES, required=True)
    ap.add_argument('--model-id', default=MODEL_ID)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--all-text-vids', action='store_true', help='encode every video in the text file, not just vids.csv')
    args = ap.parse_args()

    text_df = pd.read_json(args.data_dir / FILES[args.field], lines=True, dtype={'vid': str})
    texts = dict(zip(text_df['vid'], text_df[args.field]))
    if args.all_text_vids:
        vids = list(texts)
    else:
        vids = [line.strip() for line in open(args.data_dir / 'vids.csv') if line.strip()]

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModel.from_pretrained(args.model_id).to(device).eval()

    features = {}
    for i in tqdm(range(0, len(vids), args.batch_size)):
        chunk = vids[i:i + args.batch_size]
        inputs = tokenizer([texts.get(v) or '' for v in chunk], padding='max_length', truncation=True,
                           max_length=512, return_tensors='pt').to(device)
        with torch.no_grad():
            cls = model(**inputs)['last_hidden_state'][:, 0, :].cpu()
        features.update(zip(chunk, cls))

    out = args.data_dir / 'fea' / f'fea_{args.field}_bert-base-multilingual-cased.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, out)
    print(f'Wrote {len(features)} features to {out}')


if __name__ == '__main__':
    main()
