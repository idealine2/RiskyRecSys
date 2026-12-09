import argparse
import datetime as dt
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import HyperTuning
from recbole.trainer import hyper_tuning
from recbole.utils import init_seed, get_model, get_trainer, InputType
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import hashlib
import json
import os
import types
from pathlib import Path
import warnings

from src.models import get_model_class, CUSTOM_MODELS

warnings.filterwarnings('ignore')

from src.utils import res_path

# TF32 matmuls on Ampere/Ada GPUs (e.g. L40): much faster dense layers, negligible effect on recommendation quality
torch.set_float32_matmul_precision('high')

# compatibility fix between RecBole and Numpy
np.float_ = np.float64
np.complex_ = np.complex128
np.unicode_ = np.str_
# Fix for loading error from RecBole on Torch
_torch_load = torch.load
def _torch_load_weights_only_false(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)
torch.load = _torch_load_weights_only_false

# compatibility fix between RecBole (LightGCN) and recent SciPy: dok_matrix._update was removed
import scipy.sparse as _sp
if not hasattr(_sp.dok_matrix, "_update"):
    _sp.dok_matrix._update = lambda self, data_dict: self.update(data_dict)

# Fix for RecBole's exhaustive search: it hands hyperopt>=0.2.7 a RandomState, which needs `.integers`
class _RandomState(np.random.RandomState):
    def integers(self, low, high=None, size=None):
        return self.randint(low, high, size)
hyper_tuning.np = types.SimpleNamespace(array=np.array, prod=np.prod,
                                        random=types.SimpleNamespace(RandomState=_RandomState))

def get_args():
    def dir_path(s):
        p = res_path(s)
        if p.is_file() and p.exists():
            return p
        else:
            raise argparse.ArgumentTypeError(f"{s} is not a valid path")
    parser = argparse.ArgumentParser()
    parser.add_argument('model', help='model to tune')
    parser.add_argument("--hyper_file", type=dir_path, help="settings for tuning (default: configs/hypertuning/<model>.test)")
    parser.add_argument('--algo', default='exhaustive', choices=['exhaustive', 'random', 'bayes'])
    parser.add_argument('--max_evals', type=int, default=6)
    parser.add_argument('--cache', help='JSONL file of finished trials; trials already in it are not retrained')
    parser.add_argument('--new_trials', type=int, help='train this many combinations not yet in --cache, sampled at random '
                                                       'without replacement (overrides --algo/--max_evals)')
    parser.add_argument('--tag', default='', help='suffix for the output file (used by launch_hyper.py shards)')
    parser.add_argument('--env-config', type=dir_path, help="model to use",
                        default='configs/env.yaml')
    parser.add_argument('--dataset-config', type=dir_path, help="dataset to use",
                        default='configs/microlens.yaml')
    parser.add_argument('--training-config', type=dir_path, help="training configuration to use",
                        default='configs/training.yaml')
    parser.add_argument('--tuning', action='store_true', help='Tune the model')
    return parser.parse_args()

CACHE_FILE = None  # set from --cache: JSONL with one finished trial per line, lets an interrupted run resume
_cache = {}
new_trials_left = None  # with --new_trials: number of trainings still allowed in this process


class _EnoughTrials(Exception):
    pass


def _fingerprint(config_file_list):
    return hashlib.md5(b''.join(Path(f).read_bytes() for f in config_file_list)).hexdigest()


def _load_cache(fp):
    if CACHE_FILE and Path(CACHE_FILE).exists():
        for line in Path(CACHE_FILE).read_text().splitlines():
            entry = json.loads(line)
            if entry['fp'] == fp:  # results from different fixed configs (e.g. training.yaml) don't apply
                _cache[entry['key']] = entry['result']


def objective_function(config_dict=None, config_file_list=None):
    key = json.dumps(config_dict, sort_keys=True, default=str)
    fp = _fingerprint(config_file_list)
    if not _cache:
        _load_cache(fp)
    if key in _cache:
        print('cached, skipping training')
        return _cache[key]
    global new_trials_left
    if new_trials_left is not None:
        if new_trials_left == 0:
            raise _EnoughTrials
        new_trials_left -= 1

    if MODEL != 'SASRec' and get_model_class(MODEL).input_type == InputType.PAIRWISE:
        config_dict['train_neg_sample_args'] = {'distribution': 'uniform', 'sample_num': 1}

    # RecBole names checkpoints by timestamp (1 s resolution); shards started together would share one file
    config_dict['checkpoint_dir'] = str(Path('checkpoints/hypertuning') / f'{MODEL}_{os.getpid()}')
    config_dict['save_dataloaders'] = False  # parallel shards would race on the same file
    config = Config(model=CUSTOM_MODELS.get(MODEL, MODEL), config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config['seed'], config['reproducibility'])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model_name = MODEL
    model = get_model_class(model_name)(config, train_data._dataset).to(config['device'])
    trainer = get_trainer(config['MODEL_TYPE'], model_name)(config, model)
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, verbose=False)
    test_result = trainer.evaluate(test_data)
    Path(trainer.saved_model_file).unlink(missing_ok=True)  # only needed to reload the best epoch above

    # log sampled hyperparameters + metrics so they show in TensorBoard's HPARAMS tab
    hparams = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
               for k, v in (config_dict or {}).items()}
    metrics = {f'valid/{k}': v for k, v in best_valid_result.items()}
    metrics.update({f'test/{k}': v for k, v in test_result.items()})
    metrics['best_valid_score'] = best_valid_score
    with SummaryWriter(log_dir=f'log_tensorboard/hypertuning/{MODEL}') as writer:
        writer.add_hparams(hparams, metrics, run_name=dt.datetime.now().strftime('%H-%M-%S-%f'))

    result = {
        'model': model_name,
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }
    if CACHE_FILE:
        _cache[key] = json.loads(json.dumps(result, default=float))  # numpy scalars -> float
        with open(CACHE_FILE, 'a') as f:
            f.write(json.dumps({'fp': fp, 'key': key, 'result': _cache[key]}) + '\n')
    return result

if __name__ == '__main__':
    args = get_args()
    MODEL = args.model
    CACHE_FILE = args.cache
    res_dir = 'results/hypertuning'
    Path(res_dir).mkdir(parents=True, exist_ok=True)

    if args.new_trials is not None:
        assert args.cache, '--new_trials needs --cache'
        new_trials_left = args.new_trials
        args.algo = 'exhaustive'  # draws unseen combinations in random order; cached ones replay for free
    if args.hyper_file is None:
        args.hyper_file = res_path(f'configs/hypertuning/{MODEL}.test')

    config_file_list = [args.env_config, args.dataset_config, args.training_config]

    if MODEL in ('SASRec', 'GRU4Rec', 'BERT4Rec'):  # sequential models
        config_file_list.append(res_path('configs/sequential_recommendation.yaml'))
    if MODEL == 'RecVAE':  # shorter schedule: one RecVAE epoch = 4 passes over all interactions
        config_file_list.append(res_path('configs/models/recvae.yaml'))
    if MODEL in CUSTOM_MODELS:  # custom model, not part of RecBole
        config_file_list.append(res_path('configs/models/content_based.yaml'))

    hp = HyperTuning(objective_function=objective_function,
                     algo=args.algo,
                     early_stop=5 if args.new_trials is None else 10 ** 9,  # cached replays must not trigger it
                     max_evals=args.max_evals,
                     params_file=args.hyper_file,
                     fixed_config_file_list=config_file_list,
                     )
    try:
        hp.run()
    except _EnoughTrials:
        pass
    trial_date = dt.datetime.now().strftime('%b-%d-%Y_%H-%M-%S')

    hp.export_result(output_file=f'{res_dir}/{MODEL}_{trial_date}{args.tag}.csv')