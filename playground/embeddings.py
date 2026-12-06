"""
Experiment 2 - Embeddings (pure logic, no UI code).

An *embedding* is a list of numbers (a vector) that represents the meaning of a
piece of text. Texts with similar meaning get vectors that point in similar
directions. We use a small, free, pretrained model:

    sentence-transformers/all-MiniLM-L6-v2   (~90 MB, 384 numbers per sentence)

Key ideas implemented here:

* ``embed``                    - text  -> 384-dimensional vectors
* ``cosine_similarity_matrix`` - how similar every pair of sentences is (-1 .. 1)
* ``rank_by_similarity``       - "semantic search": which sentence best matches a query
* ``pca_2d``                   - squash 384 dimensions down to 2 so we can *roughly*
                                 draw them on screen (with big caveats, see below)
"""

from __future__ import annotations

import numpy as np

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_SENTENCES: list[str] = [
    "The cat is sleeping on the sofa.",
    "A kitten naps on the couch.",
    "Dogs love to play fetch in the park.",
    "I had pizza for dinner last night.",
    "Pasta with tomato sauce is delicious.",
    "The new laptop has a very fast processor.",
    "Python is a popular programming language.",
]
DEFAULT_QUERY = "An animal resting on furniture"


def load_embedding_model(name: str = EMBEDDING_MODEL_NAME):
    """Download (first time only) and load the pretrained embedding model on CPU."""
    # Imported here so that importing this module stays fast and light.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


def embed(model, sentences: list[str]) -> np.ndarray:
    """Convert sentences into vectors. Returns an array of shape (N, 384)."""
    vectors = model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1 (so only its *direction* matters)."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between every pair of vectors.

    cos(a, b) = (a · b) / (|a| * |b|)
    1.0 = same direction (very similar), 0 = unrelated, -1 = opposite.
    This is computed in the FULL 384-dimensional space, so it is trustworthy.
    """
    unit = _normalize(vectors)
    return unit @ unit.T


def rank_by_similarity(query_vector: np.ndarray, vectors: np.ndarray) -> list[tuple[int, float]]:
    """Return ``(sentence_index, similarity)`` pairs, best match first."""
    scores = _normalize(vectors) @ _normalize(query_vector.reshape(-1))
    order = np.argsort(-scores)
    return [(int(i), float(scores[i])) for i in order]


def pca_2d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project vectors down to 2 dimensions with PCA (Principal Component Analysis).

    PCA finds the 2 directions along which *these particular sentences* differ
    the most and keeps only those, throwing every other direction away.

    Returns ``(coords, explained_ratio)``:
      * coords          - array of shape (N, 2): x/y position for each sentence
      * explained_ratio - array of 2 numbers: fraction of the spread (variance)
                          kept by each axis. Their sum tells you how much of the
                          picture survived - often far from 100%!

    Implemented with plain numpy (SVD) so there is nothing hidden.
    """
    if vectors.shape[0] < 3:
        raise ValueError("PCA needs at least 3 sentences to draw a meaningful 2-D map.")
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    # SVD: centered = U * S * Vt. Rows of Vt are the principal directions.
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    variance = singular_values**2
    explained_ratio = variance[:2] / variance.sum()
    return coords, explained_ratio
