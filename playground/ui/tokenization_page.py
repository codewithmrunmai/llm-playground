"""Streamlit page for Experiment 1 - Tokenization."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from playground import tokenization as tk
from playground.ui.style import learn_box, token_chips

EXAMPLES = {
    "English sentence": "Large language models read text as tokens, not letters.",
    "Hindi sentence": "मुझे मशीन लर्निंग सीखना पसंद है।",
    "Same meaning: English + Hindi": "I love learning machine learning. मुझे मशीन लर्निंग सीखना पसंद है।",
    "Rare / long word": "Pneumonoultramicroscopicsilicovolcanoconiosis is unbelievably long.",
    "Code": "def add(a, b):\n    return a + b",
    "Numbers": "In 2024, 12345 + 67890 = 80235.",
}


def render() -> None:
    st.header("1️⃣ Tokenization: how an LLM 'reads' text")
    learn_box(
        "How text is split into **tokens** and mapped to **integer IDs**, why two tokenizers "
        "split the same text differently, and why **Hindi often needs many more tokens than English**.",
        "Tokenization is the very first step of the LLM pipeline:\n\n"
        "**Text → Tokens → Token IDs** → Embeddings → Transformer → Next-token probabilities.\n\n"
        "The model never sees letters - only these IDs.",
    )

    # ------------------------------------------------------------------ input
    example = st.selectbox("Pick an example (or type your own below)", list(EXAMPLES))
    text = st.text_area("Text to tokenize", EXAMPLES[example], height=100, key=f"tok_text_{example}")
    st.caption("✏️ After editing, press **⌘ + Enter** (Mac) / **Ctrl + Enter** (Windows) or click outside the box - the tokens and counts below update instantly.")
    if not text.strip():
        st.warning("Type some text to see its tokens.")
        return

    # ------------------------------------------------------ side-by-side view
    st.subheader("Side-by-side: cl100k_base vs o200k_base")
    st.caption(
        "Each coloured box is **one token** (colours only separate neighbours). "
        "`·` = a space, `↵` = a new line. A box with a **red dashed border** holds only *part* of a "
        "character, shown as raw bytes like `<0xE0 0xA4>`."
    )
    cols = st.columns(2)
    for col, enc_name in zip(cols, tk.ENCODINGS):
        tokens = tk.tokenize(text, enc_name)
        stats = tk.text_stats(text, tokens)
        with col:
            st.markdown(f"#### `{enc_name}`")
            st.caption(f"{tk.ENCODINGS[enc_name]} · exact vocabulary size: {tk.vocab_size(enc_name):,}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Tokens", stats["tokens"])
            m2.metric("Characters", stats["characters"])
            m3.metric("Chars / token", stats["chars_per_token"])
            st.markdown(token_chips([(t.display, t.is_partial) for t in tokens]), unsafe_allow_html=True)
            if stats["partial_tokens"]:
                st.caption(f"⚠️ {stats['partial_tokens']} token(s) contain only part of a character.")
            with st.expander("Show token IDs (what the model actually receives)"):
                st.code(str([t.token_id for t in tokens]), language=None)
                st.dataframe(
                    pd.DataFrame(
                        {
                            "#": range(1, len(tokens) + 1),
                            "token": [t.display for t in tokens],
                            "token ID": [t.token_id for t in tokens],
                            "bytes": [len(t.raw_bytes) for t in tokens],
                        }
                    ),
                    hide_index=True,
                )
                roundtrip = tk.decode([t.token_id for t in tokens], enc_name)
                st.caption(f"Decoding the IDs gives back the original text exactly: **{roundtrip == text}**")

    # ------------------------------------------------- English vs Hindi table
    st.subheader("English vs Hindi: same meaning, different token cost")
    st.caption("Each row is one sentence written in English and in Hindi. Numbers are token counts.")
    df = pd.DataFrame(tk.compare_english_hindi())
    st.dataframe(df, hide_index=True)

    totals = {
        enc: (df[f"{enc} · English"].sum(), df[f"{enc} · Hindi"].sum()) for enc in tk.ENCODINGS
    }
    c_en, c_hi = totals["cl100k_base"]
    o_en, o_hi = totals["o200k_base"]
    st.markdown(
        f"- With **cl100k_base**, the Hindi sentences need **{c_hi / c_en:.1f}×** as many tokens as the English ones "
        f"({c_hi} vs {c_en}).\n"
        f"- With **o200k_base**, that gap shrinks to **{o_hi / o_en:.1f}×** ({o_hi} vs {o_en}). "
        f"Hindi uses **{(1 - o_hi / c_hi) * 100:.0f}% fewer tokens** than with cl100k_base."
    )

    # ------------------------------------------------------- behind the scenes
    with st.expander("🔍 What's happening behind the scenes?"):
        st.markdown(
            """
**1. Text becomes bytes.** Every character is stored as 1-4 bytes (UTF-8).
English letters use **1 byte** each; Hindi (Devanagari) letters use **3 bytes** each.

**2. Byte-Pair Encoding (BPE) merges bytes into tokens.** During the tokenizer's
training (done once, long ago, by its authors), the most common byte sequences in a
huge text collection were merged into single tokens - e.g. `·the`, `ing`, `·learning`.
At run time the tokenizer just applies those learned merges.

**3. Tokens become IDs.** Each token has a fixed number in the vocabulary
(e.g. `·learning` → some integer). That list of integers is all the model sees.

**Why do the two tokenizers differ?**
`o200k_base` has about twice as many tokens in its vocabulary, and it was built from
more multilingual text. So whole Hindi syllables and words got their own tokens,
while `cl100k_base` often has to fall back to small byte pieces - sometimes splitting
a single character across tokens (the red dashed boxes).

**Why does the token count matter?**
- **Context window:** a model can only read a fixed number of tokens at once.
- **Cost & speed:** paid APIs charge per token, and generating each token takes time.
- **Fairness:** if one language needs 3× more tokens for the same meaning, its users
  pay more and fit less text into the context window.

**Trade-off:** a bigger vocabulary = fewer tokens per text, but a larger embedding
table inside the model (one row of numbers per vocabulary entry).
"""
        )
