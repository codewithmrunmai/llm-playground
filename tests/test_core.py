"""
Tests for the pure-logic modules. Run from the project folder with:

    pytest -q

The first run downloads the models (same as the app), so it needs internet once.
"""

import numpy as np
import pytest
import torch

from playground import embeddings as emb
from playground import generation as gen
from playground import tokenization as tk

HINDI = "मुझे मशीन लर्निंग सीखना पसंद है।"


# ------------------------------------------------------------- tokenization
@pytest.mark.parametrize("encoding", list(tk.ENCODINGS))
@pytest.mark.parametrize("text", ["Hello, world!", HINDI, "def f(x):\n    return x"])
def test_tokenize_round_trip(encoding, text):
    tokens = tk.tokenize(text, encoding)
    assert tk.decode([t.token_id for t in tokens], encoding) == text
    # Concatenating every token's bytes rebuilds the original text exactly.
    assert b"".join(t.raw_bytes for t in tokens).decode("utf-8") == text


def test_hindi_needs_fewer_tokens_in_o200k():
    assert len(tk.tokenize(HINDI, "o200k_base")) < len(tk.tokenize(HINDI, "cl100k_base"))
    for row in tk.compare_english_hindi():
        assert row["o200k_base · Hindi"] <= row["cl100k_base · Hindi"]


def test_partial_bytes_are_shown_as_hex_not_replacement_char():
    tokens = tk.tokenize(HINDI, "cl100k_base")
    partial = [t for t in tokens if t.is_partial]
    assert partial, "cl100k_base should split some Devanagari characters across tokens"
    for t in tokens:
        assert "�" not in t.display
    assert all(t.display.startswith("<0x") or "<0x" in t.display for t in partial)


def test_bytes_to_display_marks_whitespace():
    assert tk.bytes_to_display(b" hi\n") == ("·hi↵", False)
    assert tk.bytes_to_display(b"\xe0\xa4") == ("<0xE0 0xA4>", True)


# ---------------------------------------------------------- sampling maths
def test_top_p_keeps_smallest_set_reaching_p():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    assert gen.top_p_mask(probs, 0.5).tolist() == [True, False, False, False]
    assert gen.top_p_mask(probs, 0.7).tolist() == [True, True, False, False]
    assert gen.top_p_mask(probs, 0.81).tolist() == [True, True, True, False]
    assert gen.top_p_mask(probs, 1.0).all()
    assert gen.top_p_mask(probs, 0.01).tolist() == [True, False, False, False]  # top token always kept


def test_top_k():
    probs = torch.tensor([0.1, 0.4, 0.2, 0.3])
    assert gen.top_k_mask(probs, 2).tolist() == [False, True, False, True]
    assert gen.top_k_mask(probs, 0).all()


def test_temperature_effects():
    logits = torch.tensor([2.0, 1.0, 0.0])
    t1 = gen.apply_temperature(logits, 1.0)
    cold = gen.apply_temperature(logits, 0.5)
    hot = gen.apply_temperature(logits, 2.0)
    assert torch.allclose(t1, torch.softmax(logits, -1))
    assert cold[0] > t1[0] > hot[0]  # low T sharpens, high T flattens
    assert gen.apply_temperature(logits, 0.0).tolist() == [1.0, 0.0, 0.0]  # greedy


def test_sampling_distribution_is_normalised():
    dist = gen.sampling_distribution(torch.randn(100), temperature=0.8, top_p=0.9, top_k=20)
    assert abs(float(dist.final_probs.sum()) - 1.0) < 1e-5
    assert (dist.final_probs[~dist.keep_mask] == 0).all()
    assert int(dist.keep_mask.sum()) <= 20


# --------------------------------------------------------- real models
@pytest.fixture(scope="module")
def gpt2():
    return gen.load_generator("gpt2")


def test_next_token_probabilities_sum_to_one(gpt2):
    tokenizer, model = gpt2
    logits = gen.next_token_logits(tokenizer, model, gen.encode(tokenizer, "The cat sat on the"))
    assert logits.shape[0] == len(tokenizer)
    assert abs(float(torch.softmax(logits, -1).sum()) - 1.0) < 1e-4


def test_generation_continues_prompt_and_is_reproducible(gpt2):
    tokenizer, model = gpt2
    prompt = "Once upon a time"
    text1, steps = gen.generate_text(tokenizer, model, prompt, 10, 0.8, 0.9, seed=7)
    text2, _ = gen.generate_text(tokenizer, model, prompt, 10, 0.8, 0.9, seed=7)
    assert text1.startswith(prompt) and len(text1) > len(prompt)
    assert text1 == text2
    assert 1 <= len(steps) <= 10
    assert all(0 < s.probability <= 1 for s in steps)


def test_gpt2_token_display(gpt2):
    tokenizer, _ = gpt2
    ids = gen.encode(tokenizer, "Hello world")
    assert [gen.token_to_display(tokenizer, i) for i in ids] == ["Hello", "·world"]


@pytest.fixture(scope="module")
def embedding_model():
    return emb.load_embedding_model()


def test_embeddings_capture_meaning(embedding_model):
    sentences = ["The cat is sleeping on the sofa.", "A kitten naps on the couch.", "Python is a programming language."]
    vectors = emb.embed(embedding_model, sentences)
    assert vectors.shape == (3, 384)
    sim = emb.cosine_similarity_matrix(vectors)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-5)
    assert sim[0, 1] > sim[0, 2]  # cat/kitten closer than cat/python

    ranking = emb.rank_by_similarity(emb.embed(embedding_model, ["pets resting"])[0], vectors)
    assert ranking[0][0] in (0, 1)


def test_pca_2d():
    rng = np.random.default_rng(0)
    coords, ratio = emb.pca_2d(rng.normal(size=(6, 384)))
    assert coords.shape == (6, 2)
    assert 0 < ratio.sum() <= 1 and ratio[0] >= ratio[1]
    with pytest.raises(ValueError):
        emb.pca_2d(rng.normal(size=(2, 384)))
