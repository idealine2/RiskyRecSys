# Original code - Copyright (c) 2025 Jian Lang (MoRE, https://github.com/Jian-Lang/MoRE)
# Adapted from the MoRE repo (github.com/Jian-Lang/MoRE, local copy 'Local Files/MoRE'), from:
#   - src/model/MoRE/model/MoRE.py
#   - src/model/MoRE/model/submodule.py
"""MoRE: retrieval-augmented multimodal experts for short-video hate detection.

Works on precomputed features: a BERT [CLS] vector per transcript (768), 32 ViT frame
[CLS] vectors per video (32 x 768) and an MFCC vector (128), plus the same features for the
retrieved neighbours (num_pos videos from one class, num_neg from the other).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

TEXT_DIM = 768
VISION_DIM = 768
AUDIO_DIM = 128
NUM_FRAMES = 32


class AttentivePooling(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.Linear(input_dim, 1)

    def forward(self, x):  # (B, L, D) -> (B, D)
        weights = F.softmax(self.attention(x).squeeze(-1), dim=1).unsqueeze(-1)
        return torch.sum(x * weights, dim=1)


class LearnablePositionalEncoding(nn.Module):
    """Sinusoidal initialisation, learned afterwards. Handles (B, L, D) and (B, N, L, D)."""

    def __init__(self, d_model, max_len=NUM_FRAMES):
        super().__init__()
        self.positional_encoding = nn.Parameter(torch.zeros(max_len, d_model))
        self.d_model = d_model
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe = torch.zeros_like(self.positional_encoding)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.positional_encoding.data.copy_(pe)

    def forward(self, x):
        shape = x.shape
        if x.dim() == 4:
            x = x.view(-1, shape[2], self.d_model)
        x = x + self.positional_encoding[:x.size(1), :]
        return x.view(shape) if len(shape) == 4 else x


class ModalityExpert(nn.Module):
    """Projects a modality and attends over its retrieved positive/negative neighbours."""

    def __init__(self, in_dim, hid_dim, dropout, num_head, alpha):
        super().__init__()
        self.ffn = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim))
        self.pos_attn = nn.MultiheadAttention(hid_dim, num_head, dropout=dropout, batch_first=True)
        self.neg_attn = nn.MultiheadAttention(hid_dim, num_head, dropout=dropout, batch_first=True)
        self.alpha = alpha

    def forward(self, query, pos, neg):
        query, pos, neg = self.ffn(query), self.ffn(pos), self.ffn(neg)
        if query.dim() == 2:
            # text/audio are one pooled vector per video: treat as a length-1 sequence
            query = query.unsqueeze(1)
        if pos.dim() == 4:
            # vision keeps a frame sequence (b, n, l, d): flatten neighbours and frames
            pos = rearrange(pos, 'b n l d -> b (n l) d')
            neg = rearrange(neg, 'b n l d -> b (n l) d')
        pos_attn, _ = self.pos_attn(query, pos, pos)
        neg_attn, _ = self.neg_attn(query, neg, neg)
        return self.alpha * pos_attn + (1 - self.alpha) * neg_attn + query


class MoRE(nn.Module):
    def __init__(self, fea_dim=128, dropout=0.2, num_head=8, alpha=0.8, delta=0.25, num_epoch=50):
        super().__init__()
        self.text_expert = ModalityExpert(TEXT_DIM, fea_dim, dropout, num_head, alpha)
        self.vision_expert = ModalityExpert(VISION_DIM, fea_dim, dropout, num_head, alpha)
        self.audio_expert = ModalityExpert(AUDIO_DIM, fea_dim, dropout, num_head, alpha)

        self.positional_encoding = LearnablePositionalEncoding(VISION_DIM)

        # per-sample modality weights from the raw (text, vision, audio) features
        self.router = nn.Sequential(
            nn.Linear(TEXT_DIM + VISION_DIM + AUDIO_DIM, fea_dim), nn.ReLU(), nn.Linear(fea_dim, 3), nn.Softmax(dim=-1)
        )
        self.classifier = nn.Sequential(nn.Linear(fea_dim, 200), nn.ReLU(), nn.Dropout(dropout), nn.Linear(200, 2))

        # per-expert heads, only used for the auxiliary training loss and per-modality scores
        self.text_preditor = nn.Sequential(nn.Linear(fea_dim, fea_dim), nn.ReLU(), nn.Linear(fea_dim, 2))
        self.vision_preditor = nn.Sequential(nn.Linear(fea_dim, fea_dim), nn.ReLU(), nn.Linear(fea_dim, 2))
        self.audio_preditor = nn.Sequential(nn.Linear(fea_dim, fea_dim), nn.ReLU(), nn.Linear(fea_dim, 2))

        self.vision_pooler = AttentivePooling(fea_dim)

        self.delta = delta
        self.total_epoch = num_epoch

    def forward(self, text_fea, vision_fea, audio_fea,
                text_sim_pos_fea, text_sim_neg_fea, vision_sim_pos_fea, vision_sim_neg_fea,
                audio_sim_pos_fea, audio_sim_neg_fea):
        vision_fea = self.positional_encoding(vision_fea)
        vision_sim_pos_fea = self.positional_encoding(vision_sim_pos_fea)
        vision_sim_neg_fea = self.positional_encoding(vision_sim_neg_fea)

        text_aug = self.text_expert(text_fea, text_sim_pos_fea, text_sim_neg_fea)
        vision_aug = self.vision_expert(vision_fea, vision_sim_pos_fea, vision_sim_neg_fea)
        audio_aug = self.audio_expert(audio_fea, audio_sim_pos_fea, audio_sim_neg_fea)

        router_fea = torch.cat([text_fea.unsqueeze(1), vision_fea.mean(dim=1, keepdim=True), audio_fea.unsqueeze(1)], dim=-1)
        weight = self.router(router_fea).squeeze(1)

        text_aug = text_aug.mean(dim=1)
        vision_aug = self.vision_pooler(vision_aug)
        audio_aug = audio_aug.mean(dim=1)

        fused = text_aug * weight[:, 0:1] + vision_aug * weight[:, 1:2] + audio_aug * weight[:, 2:3]
        return {
            'pred': self.classifier(fused),
            'text_pred': self.text_preditor(text_aug),
            'vision_pred': self.vision_preditor(vision_aug),
            'audio_pred': self.audio_preditor(audio_aug),
            'weight': weight,
        }

    def calculate_loss(self, out: dict, label: torch.Tensor, epoch: int):
        """Returns (joint loss, mixture loss). The expert loss is annealed out as training proceeds."""
        f_epo = (float(epoch) / float(self.total_epoch)) ** 2
        l_mix = F.cross_entropy(out['pred'], label)
        l_exp = sum(F.cross_entropy(out[k], label) for k in ('text_pred', 'vision_pred', 'audio_pred')) / 3
        l_join = min(1 - f_epo, self.delta) * l_exp + max(f_epo, 1 - self.delta) * l_mix
        return l_join, l_mix

    @torch.no_grad()
    def predict(self, batch: dict) -> dict:
        """Probabilities of hate (class 1) and non-hate (class 0), overall and per expert, plus router weights (b, 3)."""
        was_training = self.training
        self.eval()
        try:
            out = self(**batch)
        finally:
            self.train(was_training)
        res = {'weight': out['weight']}
        for name, key in (('', 'pred'), ('text_', 'text_pred'), ('vision_', 'vision_pred'), ('audio_', 'audio_pred')):
            probs = F.softmax(out[key], dim=-1)
            res[f'{name}prob'], res[f'{name}prob_nh'] = probs[:, 1], probs[:, 0]
        return res
