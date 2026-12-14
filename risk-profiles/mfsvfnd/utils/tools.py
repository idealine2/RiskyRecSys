from pathlib import Path

import torch
from transformers import BertModel, BertTokenizer

MULTILINGUAL = "google-bert/bert-base-multilingual-cased"
UNCASED = "bert-base-uncased"
# optional offline copy of the multilingual BERT (e.g. for a cluster); the hub name is used when absent
LOCAL_MULTILINGUAL = Path(__file__).resolve().parent.parent / "ckp" / "bert-base-multilingual-cased"


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _multilingual_source() -> str:
    return str(LOCAL_MULTILINGUAL) if (LOCAL_MULTILINGUAL / "config.json").exists() else MULTILINGUAL


def _frozen(model: BertModel) -> BertModel:
    model = model.to(get_device())
    for param in model.parameters():
        param.requires_grad = False
    return model


def pretrain_bert_uncased_token():
    return BertTokenizer.from_pretrained(UNCASED)


def pretrain_bert_uncased_model():
    return _frozen(BertModel.from_pretrained(UNCASED))


def pretrain_bert_multi_cased_token():
    return BertTokenizer.from_pretrained(_multilingual_source(), fix_mistral_regex=True)


def pretrain_bert_multi_cased_model():
    return _frozen(BertModel.from_pretrained(_multilingual_source()))


def pretrained_text_encoder(name: str):
    """(tokenizer, frozen BERT) for 'multilingual' (default of the released runs) or 'uncased'."""
    if name == 'multilingual':
        return pretrain_bert_multi_cased_token(), pretrain_bert_multi_cased_model()
    if name == 'uncased':
        return pretrain_bert_uncased_token(), pretrain_bert_uncased_model()
    raise ValueError(f'language model not supported: {name}')
