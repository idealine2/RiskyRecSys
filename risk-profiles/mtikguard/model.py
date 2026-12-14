"""MTikGuard: multimodal (text + video) child-safety classifier.

Architecture from the MTikGuard-System project: a DistilBERT text encoder and a TimeSformer
video encoder, fused through a small MLP into a 4-way head. Each label is read through an
independent sigmoid (multi-label), see `train.py` for fine-tuning with BCE.

    from model import MTikGuard
    mtg = MTikGuard()  # loads checkpoints/finetuned
    mtg.predict("video.mp4", transcript="...", ocr="...")["probabilities"]
"""
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, TimesformerForVideoClassification

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
BASE_CHECKPOINT = HERE / "checkpoints" / "base"            # original weights, the starting point for training
FINETUNED_CHECKPOINT = HERE / "checkpoints" / "finetuned"  # multi-label fine-tuned weights, used for prediction
LOCAL_HF_DIR = HERE / "hf_models"                          # optional offline copies of the two backbones

LABELS: dict[int, str] = {0: "Adult Content", 1: "Harmful Content", 2: "Safe", 3: "Suicide"}
LABEL_NAMES = [LABELS[i] for i in sorted(LABELS)]

TEXT_MAX_LEN = 64


def _hf_source(name: str) -> str:
    """Use hf_models/<name-without-org>/ if present (offline clusters), else the Hugging Face hub name."""
    local = LOCAL_HF_DIR / name.split("/")[-1]
    return str(local) if local.is_dir() else name


def load_video_tensor(video_path: str | Path, max_frames: int = 8, image_size: int = 224) -> torch.Tensor:
    """Uniformly sample `max_frames` frames and normalize them. Returns (C, T, H, W).

    Falls back to an all-zero tensor if the video can't be read.
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def dummy() -> torch.Tensor:
        return torch.zeros(3, max_frames, image_size, image_size, dtype=torch.float32)

    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.warning(f"Could not open video: {video_path}")
        return dummy()
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            log.warning(f"Video has no frames: {video_path}")
            return dummy()
        frames = []
        for idx in np.linspace(0, total_frames - 1, max_frames, dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frame = cv2.resize(frame, (image_size, image_size))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                frame = (frame - mean) / std
            else:
                frame = np.zeros((image_size, image_size, 3), dtype=np.float32)
            frames.append(frame)
    finally:
        cap.release()

    return torch.from_numpy(np.stack(frames)).float().permute(3, 0, 1, 2)


class MTikGuard(nn.Module):
    def __init__(self, checkpoint_dir: str | Path = FINETUNED_CHECKPOINT, attn_implementation: str | None = None):
        """checkpoint_dir: folder with config.json and model.safetensors.

        attn_implementation: forwarded to the encoders ("eager" is needed for training on MPS,
        which lacks scaled_dot_product_attention with dropout).
        """
        super().__init__()
        checkpoint_dir = Path(checkpoint_dir)
        with open(checkpoint_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)

        self.num_classes: int = cfg["num_classes"]
        self.max_frames = cfg["max_frames"]
        self.image_size = cfg["image_size"]

        attn_kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
        text_src = _hf_source(cfg["text_model_name"])
        self.text_encoder = AutoModel.from_pretrained(text_src, **attn_kwargs)
        self.video_encoder = TimesformerForVideoClassification.from_pretrained(
            _hf_source(cfg["video_model_name"]), num_labels=self.num_classes,
            ignore_mismatched_sizes=True, **attn_kwargs,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(text_src)

        text_dim = self.text_encoder.config.hidden_size
        video_dim = self.video_encoder.config.hidden_size
        fusion_dim = cfg["fusion_hidden_size"]
        classifier_dim = cfg["classifier_hidden_size"]
        dropout = cfg["dropout"]

        self.text_projection = nn.Sequential(nn.Linear(text_dim, fusion_dim), nn.ReLU(), nn.Dropout(dropout))
        self.video_projection = nn.Sequential(nn.Linear(video_dim, fusion_dim), nn.ReLU(), nn.Dropout(dropout))
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, classifier_dim),
            nn.LayerNorm(classifier_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(classifier_dim, self.num_classes)

        state_dict = load_file(checkpoint_dir / "model.safetensors")
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            log.warning(f"Checkpoint load mismatch — missing: {missing}, unexpected: {unexpected}")

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """pixel_values: (B, C, T, H, W); input_ids/attention_mask: tokenizer output. Returns (B, num_classes) logits."""
        text_features = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        text_features = self.text_projection(text_features)

        try:
            video_features = self.video_encoder.timesformer(pixel_values.permute(0, 2, 1, 3, 4)).last_hidden_state[:, 0]
        except Exception as e:
            log.warning(f"Video encoder failed, falling back to zero features: {e}")
            video_features = torch.zeros(
                pixel_values.size(0), self.video_encoder.config.hidden_size,
                dtype=text_features.dtype, device=text_features.device,
            )
        video_features = self.video_projection(video_features)

        return self.classifier(self.fusion(torch.cat([text_features, video_features], dim=1)))

    def tokenize(self, texts: str | list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(texts, max_length=TEXT_MAX_LEN, truncation=True, padding="max_length", return_tensors="pt")

    @torch.no_grad()
    def predict(self, video_path: str | Path, transcript: str = "", ocr: str = "", threshold: float = 0.5) -> dict:
        """Video file + transcript/OCR text in, independent per-label sigmoid probabilities out."""
        device = next(self.parameters()).device
        text_inputs = self.tokenize(f"Audio: {transcript} | OCR: {ocr}")
        pixel_values = load_video_tensor(video_path, self.max_frames, self.image_size).unsqueeze(0)

        logits = self(
            pixel_values=pixel_values.to(device),
            input_ids=text_inputs["input_ids"].to(device),
            attention_mask=text_inputs["attention_mask"].to(device),
        )
        probs = torch.sigmoid(logits)[0]
        probabilities = {LABELS[i]: float(probs[i]) for i in range(self.num_classes)}
        assigned = [label for label, score in probabilities.items() if score >= threshold]
        return {"probabilities": probabilities, "assigned_labels": assigned, "logits": logits[0]}
