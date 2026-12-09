import argparse

import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, init_logger, get_model, get_trainer, InputType
import logging
from pathlib import Path
import json
import datetime as dt

import numpy as np

from src.utils import res_path
from src.models import CUSTOM_MODELS, get_model_class

PROJECT_ROOT = Path(__file__).parent
print(PROJECT_ROOT)

# compatibility fix between RecBole and Numpy
np.float_ = np.float64
np.complex_ = np.complex128
np.unicode_ = np.str_

# compatibility fix between RecBole (LightGCN) and recent SciPy: dok_matrix._update was removed
import scipy.sparse as _sp
if not hasattr(_sp.dok_matrix, "_update"):
    _sp.dok_matrix._update = lambda self, data_dict: self.update(data_dict)
test_log_file = PROJECT_ROOT / 'results' / "test_results.jsonl"
if not test_log_file.exists():
    test_log_file.parent.mkdir(exist_ok=True, parents=True)
    with open(test_log_file, "w") as f:
        pass


# Fix for loading error from RecBole on Torch
_torch_load = torch.load
def _torch_load_weights_only_false(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)
torch.load = _torch_load_weights_only_false

def _append_result(dst_file: Path, test_result: dict) -> None:
    """Append one result line: a killed job loses at most the line in flight."""
    with open(dst_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(test_result, ensure_ascii=False) + "\n")


def get_args():
    def dir_path(s):
        p = res_path(s)
        if p.is_file() and p.exists():
            return p
        else:
            raise argparse.ArgumentTypeError(f"{s} is not a valid path")

    parser = argparse.ArgumentParser()

    parser.add_argument('model', type=str)
    parser.add_argument('--env-config', type=dir_path, help="model to use",
                        default='configs/env.yaml')
    parser.add_argument('--dataset-config', type=dir_path, help="dataset to use",
                        default='configs/microlens.yaml')
    parser.add_argument('--training-config', type=dir_path, help="training configuration to use",
                        default='configs/training.yaml')
    parser.add_argument('--tuning', action='store_true', help='Tune the model')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()

    config_file_list = [args.env_config, args.dataset_config, args.training_config]

    model_name = args.model

    if model_name in ('SASRec', 'GRU4Rec', 'BERT4Rec'):  # sequential models - may have to update for others
        config_file_list.append(res_path('configs/sequential_recommendation.yaml'))
    if model_name in CUSTOM_MODELS:  # custom model, not part of RecBole
        config_file_list.append(res_path('configs/models/content_based.yaml'))

    # microlens.yaml disables negative sampling (for sequential models);
    # pairwise models like BPR need it to produce neg_item_id
    config_dict = {}
    if model_name != 'SASRec' and get_model_class(model_name).input_type == InputType.PAIRWISE:
        config_dict['train_neg_sample_args'] = {'distribution': 'uniform', 'sample_num': 1}
    if model_name == "EASE":
        config_dict['reg_weight'] = 100

    config = Config(model=CUSTOM_MODELS.get(model_name, model_name),
                    dataset='microlens-100k',
                    config_file_list=config_file_list,
                    config_dict=config_dict,
                    )
    init_seed(config.seed, config.reproducibility)

    init_logger(config)
    log = logging.getLogger(__name__)
    log.info(config)

    print(Path(__file__).parent)
    print(config.data_path, (Path(__file__).parent / config.data_path).exists())

    dataset = create_dataset(config)
    log.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model = get_model_class(config["model"])(config, train_data.dataset).to(config.device)
    log.info(model)

    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # model training
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data)

    # model evaluation
    test_result = trainer.evaluate(test_data)
    log.info(f"Test result:")
    log.info(test_result)
    t = {"model":model_name, "trial": dt.datetime.now().strftime('%b-%d-%Y_%H:%M:%S'), **test_result}
    _append_result(test_log_file, t)


    print(test_result)