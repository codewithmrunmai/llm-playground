"""
Experiment 1 - Tokenization (pure logic, no UI code).

A language model cannot read letters. Before anything else, text is chopped into
small pieces called *tokens*, and every token is replaced by an integer ID from a
fixed vocabulary. This module uses ``tiktoken`` - OpenAI's free, open-source
tokenizer library - to compare two real-world vocabularies:

* ``cl100k_base`` - ~100k tokens (used by GPT-3.5 / GPT-4)
* ``o200k_base``  - ~200k tokens (used by GPT-4o), with much better coverage of
                     non-English scripts such as Hindi (Devanagari)

Both are *byte-level BPE* tokenizers: text is first turned into UTF-8 bytes, then
frequently-seen byte sequences are merged into single tokens. A side effect is
that one token may contain only *part* of a character. Hindi characters take
3 bytes each in UTF-8, so a token can end in the middle of a character. We show
such tokens as hex bytes (e.g. ``<0xE0 0xA4>``) instead of a confusing "?".

Nothing here needs an API key. The first time an encoding is used, tiktoken
downloads its vocabulary file (a few MB) and caches it on disk.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

# The two encodings we compare, with a short beginner-friendly description.
ENCODINGS: dict[str, str] = {
    "cl100k_base": "~100k vocabulary - used by GPT-3.5 / GPT-4",
    "o200k_base": "~200k vocabulary - used by GPT-4o (better for many languages)",
}

# Pairs of sentences with the same meaning in English and Hindi.
# Used for the "English vs Hindi" comparison table.
ENGLISH_HINDI_PAIRS: list[tuple[str, str]] = [
    ("Hello, how are you?", "नमस्ते, आप कैसे हैं?"),
    ("The weather is very nice today.", "आज मौसम बहुत अच्छा है।"),
    (
        "I like learning about artificial intelligence.",
        "मुझे कृत्रिम बुद्धिमत्ता के बारे में सीखना पसंद है।",
    ),
    ("Language models predict the next word.", "भाषा मॉडल अगले शब्द का अनुमान लगाते हैं।"),
]


# --------------------------------------------------------------------------- #
# Helper: show bytes that are not a complete UTF-8 character as hex
# --------------------------------------------------------------------------- #
def _hex_bytes_error_handler(err: UnicodeDecodeError) -> tuple[str, int]:
    """Called by Python's decoder when it hits bytes that are not valid UTF-8.

    Instead of the default replacement character, we return a readable
    ``<0xE0 0xA4>`` string so students can *see* the raw bytes.
    """
    bad = err.object[err.start : err.end]
    # Joined with a non-breaking space so it is not turned into the "·" space marker.
    return "<" + "\u00a0".join(f"0x{b:02X}" for b in bad) + ">", err.end


# Register the handler once under a custom name so we can use errors="hexbytes".
codecs.register_error("hexbytes", _hex_bytes_error_handler)


def bytes_to_display(raw: bytes) -> tuple[str, bool]:
    """Turn the raw bytes of ONE token into a printable string.

    Returns ``(text, is_partial)`` where ``is_partial`` is True when the token
    contains an incomplete UTF-8 character (common for Hindi in cl100k_base).
    Whitespace is made visible: a space becomes "·" and a newline becomes "↵".
    """
    try:
        text = raw.decode("utf-8")
        is_partial = False
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="hexbytes")
        is_partial = True
    text = text.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")
    return text, is_partial


# --------------------------------------------------------------------------- #
# Main API
# --------------------------------------------------------------------------- #
@dataclass
class Token:
    """One token produced by the tokenizer."""

    token_id: int  # the integer the model actually sees
    display: str  # human-readable version of the token
    raw_bytes: bytes  # the exact UTF-8 bytes this token stands for
    is_partial: bool  # True if it holds only part of a character


@lru_cache(maxsize=None)
def get_encoding(name: str) -> tiktoken.Encoding:
    """Load (and cache) a tiktoken encoding such as ``"cl100k_base"``."""
    return tiktoken.get_encoding(name)


def tokenize(text: str, encoding_name: str) -> list[Token]:
    """Split ``text`` into tokens using the given encoding."""
    enc = get_encoding(encoding_name)
    ids = enc.encode(text)
    tokens = []
    for tid in ids:
        raw = enc.decode_single_token_bytes(tid)
        display, partial = bytes_to_display(raw)
        tokens.append(Token(tid, display, raw, partial))
    return tokens


def decode(token_ids: list[int], encoding_name: str) -> str:
    """Turn a list of token IDs back into text (the reverse of tokenizing)."""
    return get_encoding(encoding_name).decode(token_ids)


def vocab_size(encoding_name: str) -> int:
    """How many different tokens this encoding knows."""
    return get_encoding(encoding_name).n_vocab


def text_stats(text: str, tokens: list[Token]) -> dict[str, float]:
    """Simple counts that help compare tokenizers."""
    n_tokens = len(tokens)
    n_chars = len(text)
    return {
        "characters": n_chars,
        "words": len(text.split()),
        "tokens": n_tokens,
        "chars_per_token": round(n_chars / n_tokens, 2) if n_tokens else 0.0,
        "partial_tokens": sum(t.is_partial for t in tokens),
    }


def compare_english_hindi(
    pairs: list[tuple[str, str]] = ENGLISH_HINDI_PAIRS,
) -> list[dict[str, object]]:
    """Count tokens for each English/Hindi pair under every encoding.

    Returns one row per pair, ready to be shown as a table.
    """
    rows = []
    for english, hindi in pairs:
        row: dict[str, object] = {"English": english, "Hindi": hindi}
        for enc_name in ENCODINGS:
            en = len(get_encoding(enc_name).encode(english))
            hi = len(get_encoding(enc_name).encode(hindi))
            row[f"{enc_name} · English"] = en
            row[f"{enc_name} · Hindi"] = hi
            row[f"{enc_name} · Hindi ÷ English"] = round(hi / en, 1)
        rows.append(row)
    return rows
