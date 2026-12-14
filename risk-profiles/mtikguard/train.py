"""Fine-tune MTikGuard's head as a multi-label model (BCEWithLogitsLoss on multi-hot labels).

The released checkpoint was trained with softmax + cross-entropy; this re-trains it so the
independent per-label sigmoid probabilities are meaningful. Starts from checkpoints/base and
writes the best epoch (by validation macro-F1) to --output-dir.

    python train.py --tikharm-dir /path/to/TikHarm/Dataset \\
        --transcripts-dir /path/to/transcripts --ocr-file /path/to/ocr.jsonl

--transcripts-dir must contain <split>/transcriptions/<video_stem>.json for each split.
TikHarm is single-label per video, so this exercises BCE training but not real label co-occurrence.
"""
import argparse
import copy
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import VideoTextDataset, build_manifest
from model import BASE_CHECKPOINT, FINETUNED_CHECKPOINT, LABEL_NAMES, MTikGuard

log = logging.getLogger(__name__)


def per_label_f1(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> dict:
    """Per-label precision/recall/F1 plus macro-F1."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    tp = (preds * labels).sum(dim=0)
    fp = (preds * (1 - labels)).sum(dim=0)
    fn = ((1 - preds) * labels).sum(dim=0)
    precision = tp / (tp + fp).clamp(min=1e-8)
    recall = tp / (tp + fn).clamp(min=1e-8)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
    per_label = {name: {"precision": precision[i].item(), "recall": recall[i].item(), "f1": f1[i].item()}
                 for i, name in enumerate(LABEL_NAMES)}
    return {"per_label": per_label, "macro_f1": f1.mean().item()}


def _evaluate_loader(model: MTikGuard, loader: DataLoader, criterion, device, desc: str) -> tuple[float, dict]:
    model.eval()
    total_loss, all_logits, all_labels = 0.0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            logits = model(pixel_values=batch["pixel_values"].to(device),
                           input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device))
            labels = batch["labels"].to(device)
            total_loss += criterion(logits, labels).item() * len(labels)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    return total_loss / len(loader.dataset), per_label_f1(torch.cat(all_logits), torch.cat(all_labels))


def _log_metrics(prefix: str, loss: float, metrics: dict) -> None:
    log.info(f"{prefix} — loss={loss:.4f} macro_f1={metrics['macro_f1']:.3f}")
    for name, m in metrics["per_label"].items():
        log.info(f"    {name:<16} precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f}")


def save_checkpoint(model: MTikGuard, output_dir: Path) -> None:
    """Write config.json + model.safetensors, the layout `MTikGuard(checkpoint_dir=...)` loads."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_bytes((BASE_CHECKPOINT / "config.json").read_bytes())
    save_file(model.state_dict(), output_dir / "model.safetensors")
    log.info(f"Saved checkpoint to {output_dir}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    ap = argparse.ArgumentParser(description="Fine-tune MTikGuard as a multi-label classifier")
    ap.add_argument("--tikharm-dir", type=Path, required=True,
                    help="TikHarm 'Dataset' folder containing train/ val/ test/")
    ap.add_argument("--transcripts-dir", type=Path, default=None,
                    help="Base dir with <split>/transcriptions/<video_stem>.json Whisper outputs (default: no transcripts)")
    ap.add_argument("--ocr-file", type=Path, default=None,
                    help=".jsonl with columns vid, ocr (default: no OCR text)")
    ap.add_argument("--frame-cache-dir", type=Path, default=Path("frame_cache"),
                    help="Where decoded frame tensors are cached, one subfolder per split (~4.8MB/video)")
    ap.add_argument("--no-frame-cache", dest="frame_cache", action="store_false")
    ap.add_argument("--output-dir", type=Path, default=FINETUNED_CHECKPOINT)
    ap.add_argument("--no-test", dest="run_test", action="store_false", help="Skip evaluating on the test split")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--early-stop", type=int, default=10, help="Stop after this many epochs without improvement")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder-lr", type=float, default=1e-5)
    ap.add_argument("--unfreeze-encoders", dest="freeze_encoders", action="store_false",
                    help="Also train the text/video encoders (frozen by default)")
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    def manifest_for(split: str):
        transcripts = args.transcripts_dir / split / "transcriptions" if args.transcripts_dir else None
        return build_manifest(split, args.tikharm_dir, transcripts, args.ocr_file)

    def cache_for(split: str):
        return args.frame_cache_dir / split if args.frame_cache else None

    if not args.ocr_file:
        log.warning("No --ocr-file given: training without OCR text")
    if not args.transcripts_dir:
        log.warning("No --transcripts-dir given: training without transcripts")

    train_manifest, val_manifest = manifest_for("train"), manifest_for("val")
    log.info(f"Training on {len(train_manifest)} videos, validating on {len(val_manifest)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    log.info(f"Using device: {device}")
    # MPS has no scaled_dot_product_attention with dropout, which the default attention needs in train mode
    model = MTikGuard(BASE_CHECKPOINT, attn_implementation="eager" if device.type == "mps" else None).to(device)

    if args.freeze_encoders:
        for p in list(model.text_encoder.parameters()) + list(model.video_encoder.parameters()):
            p.requires_grad_(False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    else:
        head_params = [p for n, p in model.named_parameters() if not n.startswith(("text_encoder", "video_encoder"))]
        optimizer = torch.optim.AdamW([
            {"params": model.text_encoder.parameters(), "lr": args.encoder_lr},
            {"params": model.video_encoder.parameters(), "lr": args.encoder_lr},
            {"params": head_params, "lr": args.lr},
        ])

    def loader_for(manifest, split: str, shuffle: bool = False) -> DataLoader:
        ds = VideoTextDataset(manifest, model.tokenizer, model.max_frames, model.image_size, cache_for(split))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
                          persistent_workers=args.num_workers > 0)

    train_loader, val_loader = loader_for(train_manifest, "train", shuffle=True), loader_for(val_manifest, "val")

    criterion = nn.BCEWithLogitsLoss()
    best_f1, best_epoch, best_state, stale = -1.0, 0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs} [train]"):
            optimizer.zero_grad()
            logits = model(pixel_values=batch["pixel_values"].to(device),
                           input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device))
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch["labels"])
        train_loss /= len(train_loader.dataset)

        val_loss, metrics = _evaluate_loader(model, val_loader, criterion, device, f"epoch {epoch}/{args.epochs} [val]")
        log.info(f"epoch {epoch}/{args.epochs} — train_loss={train_loss:.4f}")
        _log_metrics("  val", val_loss, metrics)

        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = metrics["macro_f1"], epoch, 0
            save_checkpoint(model, args.output_dir)
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if args.early_stop and stale >= args.early_stop:
                log.info(f"No improvement for {stale} epochs, stopping")
                break

    log.info(f"Best checkpoint: epoch {best_epoch}, val macro_f1={best_f1:.3f}, saved to {args.output_dir}")
    model.load_state_dict(best_state)

    if args.run_test:
        test_loader = loader_for(manifest_for("test"), "test")
        loss, metrics = _evaluate_loader(model, test_loader, criterion, device, "test")
        _log_metrics("test", loss, metrics)
        with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"loss": loss, **metrics}, f, indent=2)


if __name__ == "__main__":
    main()
