# MTikGuard

Multimodal (transcript + OCR + video) safety classifier with four labels: Adult Content, Harmful Content, Safe, Suicide. Each label gets an independent sigmoid probability.

| File | Purpose |
|---|---|
| `predict.py` | Score a folder of `.mp4` videos, write a CSV of probabilities |
| `train.py` | Fine-tune with BCE on TikHarm (multi-label) |
| `model.py` | `MTikGuard` model and frame loading |
| `data.py`, `text_filters.py` | TikHarm manifest, dataset, transcript/OCR cleaning |
| `checkpoints/base/` | Original weights, the starting point for training |
| `checkpoints/finetuned/` | Multi-label fine-tuned weights, used by `predict.py` |

`config.json` in each checkpoint names the two backbones, which are downloaded from Hugging Face on first run (`distilbert-base-multilingual-cased`, `facebook/timesformer-base-finetuned-k400`). For offline machines, put copies in `hf_models/<model-name>/` and they are used instead.

```bash
pip install -r requirements.txt

python predict.py <video_dir> <transcripts.jsonl | dir of <vid>.json> <ocr.jsonl> --output_file scores.csv

python train.py --tikharm-dir <TikHarm/Dataset> --transcripts-dir <dir> --ocr-file <ocr.jsonl>
```

Training expects `<TikHarm>/Dataset/{train,val,test}/` plus `<TikHarm>/{train,val,test}_groundtruth.csv`, and transcripts at `<transcripts-dir>/<split>/transcriptions/<video>.json`.
