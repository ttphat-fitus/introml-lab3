"""Shared Sentence Transformers CLIP wrapper used by evaluation and app."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ClipModel:
    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device or choose_device()
        try:
            self.model = SentenceTransformer(model_id, revision=revision, device=self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load model {model_id}@{revision} on {self.device}. "
                "Check network access, the model revision, and sentence-transformers[image] installation. "
                f"Original error: {exc}"
            ) from exc

    def encode_images(self, images: list[Any], *, batch_size: int = 64) -> np.ndarray:
        embeddings = self.model.encode(
            images,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_texts(self, texts: list[str], *, batch_size: int = 64) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def metadata(self) -> dict[str, str]:
        return {"id": self.model_id, "revision": self.revision, "device": self.device}


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)
