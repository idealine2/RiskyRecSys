from recbole.utils import get_model

from src.cb_recommender import ContentBased

# models defined in this repo; everything else is looked up in RecBole
CUSTOM_MODELS = {
    'ContentBased': ContentBased,
}


def get_model_class(name: str):
    """Resolve a model name to its class, checking this repo's custom models before RecBole's."""
    return CUSTOM_MODELS[name] if name in CUSTOM_MODELS else get_model(name)
