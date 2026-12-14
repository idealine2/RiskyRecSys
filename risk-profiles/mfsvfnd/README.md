# MF-SVFND (fake-news detection)

Multimodal fusion network [Zhang et al., ICMR 2025] on precomputed MAE frame features, HuBERT audio features and BERT-tokenised transcript + OCR text. Binary: real vs. fake. Multilingual BERT is the default text encoder (`--text-encoder uncased` for the original one).

| File | Purpose |
|---|---|
| `train.py` | Train on FakeTT, FakeSV or both (`--dataset FakeTT+FakeSV`) |
| `mfsvfnd_predict.py` | Score unlabelled videos with a trained checkpoint |
| `model/`, `utils/` | Model, datasets / collate, trainer, metrics |

MAE and HuBERT features come from `../preprocessing/feature_extraction`, transcripts and OCR from `../preprocessing`.

```bash
pip install -r requirements.txt
python train.py --data-root <root> --dataset FakeTT          # optional: --epochs --lr --batch-size --out-dir
python mfsvfnd_predict.py <mae_dir> <transcripts.jsonl> <ocr.jsonl> <hubert_dir> --model_ckp <run>/best_epoch*.pth
```

`train.py` keeps the checkpoint with the best validation accuracy as `best_epoch<N>_<acc>.pth` in `--out-dir` (default `runs/<dataset>_<timestamp>/`), then evaluates it on the test split (`test_metrics.json`, TensorBoard logs in `tb/`).

`<root>` contains `data/` and `processed/` laid out as documented at the top of `utils/dataloader.py`; the MEP project root works as is. BERT is downloaded from Hugging Face on first use; an offline copy in `ckp/bert-base-multilingual-cased/` is used when present.
