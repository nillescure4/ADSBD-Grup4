"""Model-agnostic bidirectional image↔caption retrieval metrics.

Expected embeddings: N aligned image vectors and N aligned human-caption vectors.
The i-th caption must refer to the i-th image. Evaluate the original and
fine-tuned CLIP on the *same* ordered test gallery; never train on this data.
"""
from __future__ import annotations

from typing import Any


def evaluate_aligned_embeddings(image_embeddings: Any, caption_embeddings: Any) -> dict:
    """Return exact, deterministic rankings with fixed index tie-breaking.

    Requires numpy (already used by the P2 stack); does not load a model.
    Caller must verify that arrays are in the same one-to-one order as the
    immutable pairs.jsonl from Task 11.
    """
    import numpy as np
    a, b = np.asarray(image_embeddings, dtype=np.float64), np.asarray(caption_embeddings, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or len(a) < 2:
        raise ValueError('Expected two N×D arrays with same shape and N>=2')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError('Embeddings contain NaN/Inf')
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    if np.any(an <= 1e-12) or np.any(bn <= 1e-12):
        raise ValueError('Zero-norm embedding')
    sim = (a / an[:, None]) @ (b / bn[:, None]).T

    def metrics(matrix: Any) -> dict:
        order = np.argsort(-matrix, axis=1, kind='stable')
        ranks = np.argmax(order == np.arange(len(order))[:, None], axis=1) + 1
        n = len(ranks)
        return {'recall_at_1': float(np.mean(ranks <= 1)),
                'recall_at_5': float(np.mean(ranks <= min(5, n))),
                'recall_at_10': float(np.mean(ranks <= min(10, n))),
                'mrr': float(np.mean(1.0 / ranks)),
                'mean_rank': float(np.mean(ranks)),
                'median_rank': float(np.median(ranks))}

    return {'gallery_size': len(a), 'image_to_text': metrics(sim),
            'text_to_image': metrics(sim.T),
            'warning': 'Single human caption per image; overlap may create unrecognized valid alternatives.'}
