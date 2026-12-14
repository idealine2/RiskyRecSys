# MoRE (hate detection)

Retrieval-augmented multimodal experts [Lang et al., WWW 2025], reimplemented on precomputed features with a multilingual text encoder. Predicts hate vs. non-hate for each video (`prob_hate`, plus per-modality probabilities and router weights).

| File | Purpose |
|---|---|
| `predict.py` | Score an unlabelled dataset, write a CSV |
| `train.py` | Train on HateMM, write `runs/<timestamp>/{best_model.pth, config.json, train.log, test_metrics.json}` |
| `model.py`, `data.py` | Model and HateMM dataset |
| `prepare/build_retrieval.py` | Build `retrieval/all_modal.jsonl` (the neighbours training uses) and the retrieval bank features |
| `prepare/extract_text_features.py` | BERT features of transcripts / OCR |
| `prepare/segment_front_back.py`, `prepare/extract_front_back_features.py` | Foreground/background frame features (retrieval only) |
| `checkpoints/hatemm/` | Trained weights and hyper-parameters, used by `predict.py` by default |
| `data/HateMM/` | The derived HateMM features, labels, splits and retrieval index needed by both scripts |

MFCC, ViT frame features, transcripts and OCR come from `../preprocessing`.

```bash
pip install -r requirements.txt

python predict.py --dataset-dir <dataset>             # optional: --ckpt runs/<run>  --out scores.csv
python train.py                                       # optional: --lr, --dropout, --alpha, --run-dir ...
```

`predict.py` needs `<dataset>/speech.jsonl` (`vid`, `transcript`), `fea/fea_audio_mfcc.pt` and `fea/fea_frames_32_google-vit-base-16-224.pt` (or `...batch_<i>.pt` parts). Neighbours come from the HateMM train+valid bank in `data/HateMM`; the BERT transcript feature is extracted on first use and cached in `<dataset>/fea/`.

To rebuild the HateMM retrieval data from raw features: `extract_text_features.py --field transcript|ocr`, `segment_front_back.py`, `extract_front_back_features.py`, then `build_retrieval.py`.
