# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - src/main.py
#   - src/utils/core_utils.py (seeding, device, metrics, early stopping)
"""Train MoRE on HateMM (binary hate / non-hate) from precomputed features.

    python train.py                       # defaults reproduce the released run
    python train.py --lr 1e-3 --dropout 0.3 --run-dir runs/my_run

Writes <run-dir>/best_model.pth (best validation macro-F1), config.json (hyper-parameters,
read by predict.py), train.log and, unless --no-test is given, test_metrics.json.
Point predict.py at the run dir with --ckpt.
"""
import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import HateMMDataset, collate
from model import MoRE

HERE = Path(__file__).resolve().parent
log = logging.getLogger("train")


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_metrics(preds: list[int], labels: list[int]) -> dict:
    """Accuracy, macro P/R/F1, and per-class P/R/F1 (a = non-hate, b = hate)."""
    kw = dict(labels=[0, 1], zero_division=0)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average=None, **kw)
    mp, mr, mf, _ = precision_recall_fscore_support(labels, preds, average="macro", **kw)
    return {
        "acc": accuracy_score(labels, preds), "macro_f1": mf, "macro_prec": mp, "macro_rec": mr,
        "a_f1": f[0], "a_prec": p[0], "a_rec": r[0], "b_f1": f[1], "b_prec": p[1], "b_rec": r[1],
    }


def evaluate(model: MoRE, loader: DataLoader, device: str, name: str) -> dict:
    model.eval()
    losses, preds, labels = [], [], []
    for batch in tqdm(loader, desc=name):
        batch.pop("vids")
        inputs = {k: v.to(device) for k, v in batch.items()}
        label = inputs.pop("label")
        with torch.no_grad():
            pred = model(**inputs)["pred"]
            losses.append(torch.nn.functional.cross_entropy(pred, label).item())
        preds += pred.argmax(dim=1).tolist()
        labels += label.tolist()
    metrics = {"loss": float(np.mean(losses)), **compute_metrics(preds, labels)}
    log.info(f"{name}: loss={metrics['loss']:.5f} acc={metrics['acc']:.5f} macro_f1={metrics['macro_f1']:.5f} "
             f"macro_prec={metrics['macro_prec']:.5f} macro_rec={metrics['macro_rec']:.5f}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MoRE on HateMM")
    ap.add_argument("--data-dir", type=Path, default=HERE / "data" / "HateMM")
    ap.add_argument("--run-dir", type=Path, default=None, help="default: runs/<timestamp>")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8, help="epochs without validation macro-F1 improvement before stopping")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.8, help="weight of positive vs negative retrieved neighbours")
    ap.add_argument("--delta", type=float, default=0.25, help="weight of the expert loss")
    ap.add_argument("--fea-dim", type=int, default=128)
    ap.add_argument("--num-head", type=int, default=8)
    ap.add_argument("--num-pos", type=int, default=30, help="retrieved non-hate neighbours per video")
    ap.add_argument("--num-neg", type=int, default=90, help="retrieved hate neighbours per video")
    ap.add_argument("--text-encoder", default="google-bert/bert-base-multilingual-cased",
                    help="BERT that produced the transcript features; stored in config.json for predict.py")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-test", dest="run_test", action="store_false", help="skip evaluating on the test split")
    args = ap.parse_args()

    run_dir = args.run_dir or HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log")])
    set_seed(args.seed)
    device = get_device()
    log.info(f"Run dir {run_dir}, device {device}, args {vars(args)}")

    config = {"fea_dim": args.fea_dim, "num_head": args.num_head, "dropout": args.dropout, "alpha": args.alpha,
              "delta": args.delta, "num_pos": args.num_pos, "num_neg": args.num_neg, "text_encoder": args.text_encoder}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    def loader(split: str, shuffle: bool) -> DataLoader:
        ds = HateMMDataset(args.data_dir, split, args.num_pos, args.num_neg)
        return DataLoader(ds, batch_size=args.batch_size, collate_fn=collate, num_workers=args.num_workers,
                          shuffle=shuffle, generator=torch.Generator().manual_seed(args.seed))

    train_loader, valid_loader = loader("train", True), loader("valid", False)

    model = MoRE(args.fea_dim, args.dropout, args.num_head, args.alpha, args.delta, args.epochs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1, stale, ckpt = None, 0, run_dir / "best_model.pth"
    for epoch in range(args.epochs):
        model.train()
        losses, preds, labels = [], [], []
        for batch in tqdm(train_loader, desc=f"epoch {epoch} [train]"):
            batch.pop("vids")
            inputs = {k: v.to(device) for k, v in batch.items()}
            label = inputs.pop("label")
            out = model(**inputs)
            loss, _ = model.calculate_loss(out, label, epoch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            preds += out["pred"].argmax(dim=1).tolist()
            labels += label.tolist()
        train_metrics = compute_metrics(preds, labels)
        log.info(f"epoch {epoch} train: loss={np.mean(losses):.5f} acc={train_metrics['acc']:.5f} "
                 f"macro_f1={train_metrics['macro_f1']:.5f}")

        val = evaluate(model, valid_loader, device, f"epoch {epoch} [valid]")
        # a tie counts as an improvement, as in the original EarlyStopping
        if best_f1 is None or val["macro_f1"] >= best_f1:
            best_f1, stale = val["macro_f1"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
            log.info(f"No improvement: {stale} of {args.patience}")
            if stale >= args.patience:
                log.info(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    log.info(f"Best validation macro-F1 {best_f1:.5f}, saved to {ckpt}")
    if args.run_test:
        metrics = evaluate(model, loader("test", False), device, "test")
        with open(run_dir / "test_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
