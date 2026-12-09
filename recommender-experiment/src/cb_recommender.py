import logging

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from recbole.utils import InputType
from recbole.model.abstract_recommender import GeneralRecommender

from src.utils import res_path

log = logging.getLogger(__name__)


class ContentBased(GeneralRecommender):
    """
    Content-based recommender on frozen pre-trained item embeddings (nothing is trained by gradient).

    Config (see configs/content_based.yaml):
    - cb_embeddings: {name: path to .npy, rows ordered by raw item id 1..N}
    - cb_modalities: which of the named embeddings to use, e.g. [text, image]
    - cb_fusion:     'concat' (weighted concatenation) | 'mean' (weighted average, needs cb_svd_dim)
    - cb_weights:    {name: weight}, default 1.0
    - cb_svd_dim:    TruncatedSVD size. concat: applied to the fused matrix; mean: applied per modality
                     so all modalities share one dimension. 0 = off (concat only)
    - cb_scorer:     'profile' (cosine to mean of the user's item vectors) | 'svm' (per-user LinearSVC)
    """

    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.n_users = dataset.user_num
        self.n_items = dataset.item_num

        self.scorer = config['cb_scorer'] or 'profile'
        if self.scorer not in ('profile', 'svm'):
            raise ValueError(f"cb_scorer must be 'profile' or 'svm', got {self.scorer!r}")

        feats = self._build_item_features(config, dataset)  # [n_items, d], L2-normalised, row 0 = padding
        self.register_buffer('item_features', torch.from_numpy(feats))

        self.inter_matrix = dataset.inter_matrix(form='csr').astype(np.float32)
        assert self.inter_matrix.shape == (self.n_users, self.n_items)

        self.svm_C = float(config['cb_svm_C'] or 1.0)
        self.svm_neg_ratio = int(config['cb_svm_neg_ratio'] or 4)
        self._rng = np.random.default_rng(config['seed'])
        self._svm_cache = {}  # user -> (w, b) or None

        if self.scorer == 'profile':
            # mean of interacted item vectors, L2-normalised: [n_users, d]
            profiles = normalize(self.inter_matrix @ feats)
            self.register_buffer('user_profiles', torch.from_numpy(np.asarray(profiles, dtype=np.float32)))

        # RecBole's trainer needs at least one parameter; it never receives a gradient
        self.fake_loss = nn.Parameter(torch.zeros(1))

    # ------------------------------------------------------------------ features
    @staticmethod
    def _load_modality(path, dataset, n_items):
        """Load an .npy whose row i holds raw item id i+1 and align it to RecBole's internal item ids."""
        raw = np.load(res_path(path))
        tokens = dataset.field2id_token[dataset.iid_field]  # internal id -> raw token ('[PAD]' at 0)
        out = np.zeros((n_items, raw.shape[1]), dtype=np.float32)
        for internal, tok in enumerate(tokens):
            if internal == 0:
                continue
            row = int(tok) - 1
            if row < len(raw):
                out[internal] = raw[row]
        return out

    def _build_item_features(self, config, dataset):
        sources = config['cb_embeddings']
        names = config['cb_modalities']
        if isinstance(names, str):
            names = names.split('+')  # 'text+image' (hypertuning can't use list-valued choices)
        unknown = [n for n in names if n not in sources]
        if unknown:
            raise ValueError(f'cb_modalities {unknown} not in cb_embeddings {list(sources)}')

        fusion = config['cb_fusion'] or 'concat'
        # per-modality <name>_weight keys win; fall back to the legacy cb_weights dict (older checkpoints), then 1.0
        legacy = config['cb_weights'] or {}
        weights = {}
        for n in sources:
            w = config[f'{n}_weight']
            weights[n] = float(w if w is not None else legacy.get(n, 1.0))
        svd_dim = int(config['cb_svd_dim'] or 0)
        if fusion not in ('concat', 'mean'):
            raise ValueError(f"cb_fusion must be 'concat' or 'mean', got {fusion!r}")
        if fusion == 'mean' and len(names) > 1 and svd_dim <= 0:
            raise ValueError("cb_fusion='mean' needs cb_svd_dim > 0 to bring modalities to one size")

        seed = config['seed']
        parts = []
        for name in names:
            x = normalize(self._load_modality(sources[name], dataset, self.n_items))  # equal footing before weighting
            if fusion == 'mean' and svd_dim > 0:
                x = self._svd(x, svd_dim, seed)
            parts.append(float(weights.get(name, 1.0)) * x)
            log.info('content-based modality %s: %s, weight %s', name, x.shape, weights.get(name, 1.0))

        if fusion == 'mean':
            fused = sum(parts) / sum(float(weights.get(n, 1.0)) for n in names)
        else:
            fused = np.hstack(parts)
            if svd_dim > 0:
                fused = self._svd(fused, svd_dim, seed)

        fused[0] = 0.0  # padding item
        return normalize(fused).astype(np.float32)

    @staticmethod
    def _svd(x, dim, seed):
        dim = min(dim, x.shape[1] - 1)
        return TruncatedSVD(n_components=dim, random_state=seed).fit_transform(x).astype(np.float32)

    # ------------------------------------------------------------------ scoring
    def _svm_weights(self, user):
        """Fit (and cache) a linear SVM for one user: positives = their items, negatives = sampled unseen items."""
        if user in self._svm_cache:
            return self._svm_cache[user]
        pos = self.inter_matrix[user].indices
        if len(pos) == 0:
            self._svm_cache[user] = None
            return None
        unseen = np.setdiff1d(np.arange(1, self.n_items), pos, assume_unique=True)
        neg = self._rng.choice(unseen, size=min(len(unseen), self.svm_neg_ratio * len(pos)), replace=False)
        idx = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        x = self.item_features[idx].cpu().numpy()
        clf = LinearSVC(C=self.svm_C, class_weight='balanced').fit(x, y)
        wb = (torch.from_numpy(clf.coef_[0].astype(np.float32)), float(clf.intercept_[0]))
        self._svm_cache[user] = wb
        return wb

    def _score_users(self, users):
        """[len(users), n_items] scores."""
        if self.scorer == 'profile':
            return self.user_profiles[users] @ self.item_features.T
        scores = torch.zeros(len(users), self.n_items, device=self.item_features.device)
        for row, u in enumerate(users.tolist()):
            wb = self._svm_weights(u)
            if wb is not None:
                w, b = wb
                scores[row] = self.item_features @ w.to(scores.device) + b
        return scores

    # ------------------------------------------------------------------ RecBole API
    def calculate_loss(self, interaction):
        return (self.fake_loss * 0).sum()

    def predict(self, interaction):
        users = interaction[self.USER_ID]
        items = interaction[self.ITEM_ID]
        uniq, inv = torch.unique(users, return_inverse=True)
        return self._score_users(uniq)[inv, items]

    def full_sort_predict(self, interaction):
        users = interaction[self.USER_ID]
        return self._score_users(users).flatten()
