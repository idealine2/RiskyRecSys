# Adapted from the MF-SVFND codebase (model_codebases/MF_SVFND in the MEP project), from:
#   - main.py (arguments, seeding)
#   - run.py  (datasets, data loaders, joint-training sampler, model and trainer set-up)
"""Train MF-SVFND (fake-news detection) on FakeTT, FakeSV or both, from precomputed MAE / HuBERT features.

    python train.py --data-root <root> --dataset FakeTT
    python train.py --data-root <root> --dataset FakeTT+FakeSV --balance sqrt

<root> holds the datasets in the layout described in utils/dataloader.py (the MEP project root works as is).
Writes best_epoch<N>_<val acc>.pth (best validation accuracy), test_metrics.json (final test with that
checkpoint) and TensorBoard logs to --out-dir. Pass the .pth to mfsvfnd_predict.py with --model_ckp.
"""
import argparse
import random
import warnings
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from model.MFSVFND import MFSVFNDModel
from utils.dataloader import MFSVFNDDataset, fakett_collate_fn
from utils.tools import pretrained_text_encoder
from utils.Trainer import Trainer

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int, seed: int) -> None:
    np.random.seed(seed)


def get_dataloaders(args, tokenizer) -> dict:
    # "FakeTT+FakeSV" = joint training on the union of the listed datasets
    names = args.dataset.split('+')

    def build(split):
        parts = [MFSVFNDDataset(split, tokenizer, n, args.data_root, args.datamode) for n in names]
        return parts[0] if len(parts) == 1 else ConcatDataset(parts)

    train_set, val_set, test_set = build('train.txt'), build('val.txt'), build('test.txt')

    # Joint training: FakeSV has ~2x the training videos of FakeTT. Re-weight so it does not dominate.
    # balance: none = plain shuffle, sqrt = weight 1/sqrt(len) per dataset (mild), equal = weight 1/len.
    train_sampler = None
    if isinstance(train_set, ConcatDataset) and args.balance != 'none':
        power = 0.5 if args.balance == 'sqrt' else 1.0
        weights = []
        for d in train_set.datasets:
            weights += [1.0 / (len(d) ** power)] * len(d)
        train_sampler = WeightedRandomSampler(weights, num_samples=len(train_set), replacement=True)
        print('train sizes:', {n: len(d) for n, d in zip(names, train_set.datasets)}, 'balance:', args.balance)

    common = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=partial(seed_worker, seed=args.seed), collate_fn=fakett_collate_fn)
    return {
        # drop_last only for training (BatchNorm needs more than one sample); val/test use every video
        'train': DataLoader(train_set, shuffle=train_sampler is None, sampler=train_sampler, drop_last=True, **common),
        'val': DataLoader(val_set, shuffle=False, **common),
        'test': DataLoader(test_set, shuffle=False, **common),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Train MF-SVFND')
    ap.add_argument('--data-root', type=Path, default=HERE, help='folder containing data/ and processed/ (see utils/dataloader.py)')
    ap.add_argument('--dataset', default='FakeTT', help='FakeTT, FakeSV, or FakeTT+FakeSV (joint)')
    ap.add_argument('--balance', default='sqrt', choices=['none', 'sqrt', 'equal'], help='joint training: per-dataset sampling weight')
    ap.add_argument('--datamode', default='transcript+ocr', choices=['transcript+ocr', 'ocr', 'transcript'])
    ap.add_argument('--text-encoder', default='multilingual', choices=['multilingual', 'uncased'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--epoch-stop', type=int, default=5, help='stop after this many epochs without validation-accuracy improvement')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--num-workers', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=2024)
    ap.add_argument('--out-dir', type=Path, default=None, help='default: runs/<dataset>_<timestamp>')
    args = ap.parse_args()
    print(args)

    out_dir = args.out_dir or HERE / 'runs' / f"{args.dataset}_{datetime.now():%Y%m%d-%H%M%S}"
    seed_everything(args.seed)

    tokenizer, text_model = pretrained_text_encoder(args.text_encoder)
    model = MFSVFNDModel(fea_dim=128, dropout=args.dropout, text_model=text_model)
    dataloaders = get_dataloaders(args, tokenizer)

    trainer = Trainer(model=model, dataloaders=dataloaders, lr=args.lr, epochs=args.epochs,
                      epoch_stop=args.epoch_stop, save_dir=out_dir, writer=SummaryWriter(out_dir / 'tb'))
    trainer.train()


if __name__ == '__main__':
    main()
