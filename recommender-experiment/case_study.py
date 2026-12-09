import argparse
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, get_trainer
from recbole.utils.case_study import full_sort_topk

from src.models import get_model_class
from src.utils import res_path

# compatibility fix between RecBole and Numpy
np.float_ = np.float64
# RecBole's evaluator metrics still use the removed aliases; its Config normally
# sets these, but here the config is loaded from the checkpoint instead
np.bool = np.bool_
np.int = np.int_
np.float = np.float64
np.object = np.object_
np.complex_ = np.complex128
np.unicode_ = np.str_

# Fix for loading error from RecBole on Torch
_torch_load = torch.load
def _torch_load_weights_only_false(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)
torch.load = _torch_load_weights_only_false

CHECKPOINT_DIR = Path('checkpoints').resolve()
RESULTS_DIR = Path('results').resolve()
TEST_LOG_FILE = RESULTS_DIR / 'test_results.jsonl'
USER_METRIC_KS = (1, 3, 10)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str)
    parser.add_argument('--dataset', type=str, default='microlens-100k')
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--checkpoint', type=str, default=None)
    return parser.parse_args()

def get_best_model(model: str, dataset: str) -> Path:
    """
    Searches through saved checkpoints for the given model/dataset and returns
    the path to the one with the highest recorded validation score.
    :param model: model name
    :param dataset: dataset name
    """
    candidates = sorted((CHECKPOINT_DIR).glob(f'{model}-*.pth'))

    best_path, best_score = None, -float('inf')
    for path in candidates:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint['config']['dataset'] != dataset: continue
        score = checkpoint['best_valid_score']
        if score > best_score: best_path, best_score = path, score

    if best_path is None:
        raise FileNotFoundError(f"No checkpoints found for model '{model}' on dataset '{dataset}' in {CHECKPOINT_DIR}")
    return best_path

def load_data_and_model(model_file: str):
    """
    Loads the filtered dataset, dataloaders and trained model from a checkpoint.
    Equivalent to recbole.quick_start.load_data_and_model, without pulling in ray.
    """
    checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    init_seed(config['seed'], config['reproducibility'])

    # Checkpoints may store a relative/foreign data_path (e.g. trained on a cluster); point it at the local data dir
    local_data = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', str(config['dataset']))
    if not os.path.isdir(os.path.join(str(config['data_path']))) and os.path.isdir(local_data):
        print(f"[warn] data_path {config['data_path']!r} not found; using {local_data!r}")
        config['data_path'] = local_data

    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config['seed'], config['reproducibility'])
    if config['model'] == 'ItemKNN':
        # RecBole's ItemKNN only accepts 'item' or 'user'; a stored config may hold something else
        raw = config['knn_method'] if 'knn_method' in config else None
        method = str(raw).strip().lower() if raw is not None else ''
        if method not in ('item', 'user'):
            print(f"[warn] checkpoint knn_method={raw!r} is invalid; using 'item'")
            method = 'item'
        config['knn_method'] = method
    model = get_model_class(config['model'])(config, train_data._dataset).to(config['device'])
    model.load_state_dict(checkpoint['state_dict'])
    model.load_other_parameter(checkpoint.get('other_parameter'))

    return config, model, dataset, train_data, valid_data, test_data

def get_test_recommendations(model, dataset, test_data, k: int, batch_size: int) -> pd.DataFrame:
    """
    Runs full-sort top-k inference for every user present in the test set and
    returns their recommendations as external (token) ids.
    """
    uid_field = test_data.dataset.uid_field
    iid_field = test_data.dataset.iid_field

    if test_data.is_sequential:
        # One ranking per test ROW (a user may have several), matching the trainer's evaluation;
        # 'test_row' numbers a user's rows in dataset order.
        ds = test_data.dataset
        n_rows = len(ds)
        model.eval()
        rows, seen = [], {}
        with torch.no_grad():
            for start in range(0, n_rows, batch_size):
                batch = ds[np.arange(start, min(start + batch_size, n_rows))]
                scores = model.full_sort_predict(batch.to(model.device)).view(-1, ds.item_num)
                scores[:, 0] = -np.inf  # [pad]
                topk_scores, topk_index = torch.topk(scores, k)
                external_uids = dataset.id2token(uid_field, batch[uid_field].cpu().numpy())
                external_iids = dataset.id2token(iid_field, topk_index.cpu().numpy())
                topk_scores = topk_scores.cpu().numpy()
                for user, item_row, score_row in zip(external_uids, external_iids, topk_scores):
                    test_row = seen.get(user, 0)
                    seen[user] = test_row + 1
                    for rank, (item, score) in enumerate(zip(item_row, score_row), start=1):
                        rows.append({'user': user, 'test_row': test_row, 'rank': rank,
                                     'item': item, 'score': float(score)})
        return pd.DataFrame(rows)

    uid_series = np.unique(test_data.dataset.inter_feat[uid_field].numpy())

    rows = []
    for start in range(0, len(uid_series), batch_size):
        batch_uids = uid_series[start:start + batch_size]
        topk_scores, topk_index = full_sort_topk(batch_uids, model, test_data, k, device=model.device)

        external_uids = dataset.id2token(uid_field, batch_uids)
        external_iids = dataset.id2token(iid_field, topk_index.cpu().numpy())
        topk_scores = topk_scores.cpu().numpy()

        for user, item_row, score_row in zip(external_uids, external_iids, topk_scores):
            for rank, (item, score) in enumerate(zip(item_row, score_row), start=1):
                rows.append({'user': user, 'rank': rank, 'item': item, 'score': float(score)})

    return pd.DataFrame(rows)

def get_user_level_metrics(model, dataset, test_data, batch_size: int) -> pd.DataFrame:
    """
    Computes NDCG@k, MRR and Hit@k on the test set separately for every test user
    (k in USER_METRIC_KS). History items are masked as in the standard evaluation.
    MRR is the reciprocal rank of the first relevant item within the largest k.
    """
    uid_field = test_data.dataset.uid_field
    uid_series = np.unique(test_data.dataset.inter_feat[uid_field].numpy())
    max_k = max(USER_METRIC_KS)
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2))

    def row_metrics(user, ranked, positives):
        hits = np.isin(ranked, positives)
        row = {'user': user}
        for k in USER_METRIC_KS:
            idcg = discounts[:min(len(positives), k)].sum()
            row[f'NDCG@{k}'] = float((hits[:k] * discounts[:k]).sum() / idcg)
        first_hit = np.flatnonzero(hits)
        row['MRR'] = float(1.0 / (first_hit[0] + 1)) if len(first_hit) else 0.0
        for k in USER_METRIC_KS:
            row[f'Hit@{k}'] = float(hits[:k].any())
        return row

    if test_data.is_sequential:
        # The sequential trainer evaluates every test ROW (one prefix -> its target item) on its own,
        # with no history masking, and averages over rows. A user can have several test rows
        # (custom split), so score per row and then average the rows per user.
        ds = test_data.dataset
        n_rows = len(ds)
        iid_field = ds.iid_field
        model.eval()
        rows = []
        with torch.no_grad():
            for start in range(0, n_rows, batch_size):
                batch = ds[np.arange(start, min(start + batch_size, n_rows))]
                scores = model.full_sort_predict(batch.to(model.device)).view(-1, ds.item_num)
                scores[:, 0] = -np.inf  # [pad]
                topk_index = torch.topk(scores, max_k).indices.cpu().numpy()
                targets = batch[iid_field].cpu().numpy()
                external_uids = dataset.id2token(uid_field, batch[uid_field].cpu().numpy())
                for user, ranked, target in zip(external_uids, topk_index, targets):
                    rows.append(row_metrics(user, ranked, np.array([target])))
        return pd.DataFrame(rows).groupby('user', sort=False).mean().reset_index()

    positives_of = lambda uid: test_data.uid2positive_item[uid].cpu().numpy()

    rows = []
    for start in range(0, len(uid_series), batch_size):
        batch_uids = uid_series[start:start + batch_size]
        _, topk_index = full_sort_topk(batch_uids, model, test_data, max_k, device=model.device)
        topk_index = topk_index.cpu().numpy()
        external_uids = dataset.id2token(uid_field, batch_uids)

        for uid, user, ranked in zip(batch_uids, external_uids, topk_index):
            rows.append(row_metrics(user, ranked, positives_of(uid)))

    return pd.DataFrame(rows)

def log_test_metrics(config, model, test_data, model_name: str, checkpoint_path: Path) -> dict:
    """
    Evaluates the loaded model on the test set and appends the metrics as one
    line to the shared test results log (same format as main.py).
    """
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    test_result = trainer.evaluate(test_data, load_best_model=False)

    entry = {
        'model': model_name,
        'trial': dt.datetime.now().strftime('%b-%d-%Y_%H%M:%S'),
        'source': 'case_study',
        'checkpoint': checkpoint_path.name,
        **test_result,
    }
    TEST_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return test_result

if __name__ == '__main__':
    args = get_args()

    if args.checkpoint is None:
        checkpoint_path = get_best_model(args.model, args.dataset)
    else:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'checkpoint supplied not found: {checkpoint_path}')
        
    print(f"Loading best checkpoint for {args.model} on {args.dataset}: {checkpoint_path}")

    config, model, dataset, train_data, valid_data, test_data = load_data_and_model(
        model_file=str(checkpoint_path),
    )

    test_result = log_test_metrics(config, model, test_data, args.model, checkpoint_path)
    print(f"Test result: {test_result}")
    print(f"Logged test metrics to {TEST_LOG_FILE}")

    recommendations = get_test_recommendations(
        model, dataset, test_data, k=args.topk, batch_size=args.batch_size
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / 'top_10_recs' / f'{args.model}-{args.dataset}-top{args.topk}.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output_path, index=False)
    print(f"Saved {len(recommendations)} recommendations to {output_path}")

    user_metrics = get_user_level_metrics(model, dataset, test_data, batch_size=args.batch_size)
    metrics_path = RESULTS_DIR / "user_level_metrics" / f'{args.model}-{args.dataset}-user_metrics.csv'
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    user_metrics.to_csv(metrics_path, index=False)
    print(f"Saved user-level metrics for {len(user_metrics)} users to {metrics_path}")
