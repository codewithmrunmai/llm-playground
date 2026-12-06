"""
Tiny LLM Playground - main entry point.

Run with:
    streamlit run app.py

This file only sets up the page and the sidebar navigation. Each experiment
lives in its own module inside ``playground/ui/``.
"""

import streamlit as st

from playground.ui import embeddings_page, generation_page, tokenization_page

st.set_page_config(page_title="Tiny LLM Playground", page_icon="🧪", layout="wide")


def home() -> None:
    st.title("🧪 Tiny LLM Playground")
    st.markdown(
        "Explore **how a Large Language Model works** with three hands-on experiments. "
        "Everything runs **on your own computer** with small, free, pretrained models - "
        "no API keys, no training."
    )

    st.subheader("The big picture: one trip through an LLM")
    st.code(
        """  "I love AI"                                   your text
       │
       ▼  1. TOKENIZATION      split into tokens → integer IDs     [40, 3021, 15592]
       │
       ▼  2. EMBEDDINGS        each ID → a vector of numbers        [0.12, -0.53, ...]
       │
       ▼     TRANSFORMER       layers mix the vectors using context
       │
       ▼  3. GENERATION        probabilities for the NEXT token     ' and' 21%, '!' 9%, ...
       │                       sample one, append it, repeat ↺
       ▼
  "I love AI and ..."                             generated text""",
        language=None,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 1️⃣ Tokenization")
        st.markdown(
            "See how text is split into tokens. Compare **cl100k_base** vs **o200k_base**, "
            "and why **Hindi** costs more tokens than English."
        )
    with c2:
        st.markdown("#### 2️⃣ Embeddings")
        st.markdown(
            "Turn sentences into vectors, measure **cosine similarity**, try **semantic search**, "
            "and learn why a 2-D map can mislead."
        )
    with c3:
        st.markdown("#### 3️⃣ Text Generation")
        st.markdown(
            "Watch **GPT-2** pick the next token. Play with **Temperature**, **Top-p** and "
            "**max_new_tokens** and see the probabilities change."
        )

    st.info(
        "👈 **Pick an experiment in the sidebar.** The first time you open Experiments 2 and 3 the "
        "models are downloaded (one time only, needs internet). After that everything works offline."
    )


PAGES = {
    "🏠 Home": home,
    "1️⃣ Tokenization": tokenization_page.render,
    "2️⃣ Embeddings": embeddings_page.render,
    "3️⃣ Text Generation": generation_page.render,
}

with st.sidebar:
    st.title("🧪 Tiny LLM Playground")
    choice = st.radio("Experiments", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption(
        "Models used (all free & local):\n\n"
        "- Tokenizers: `cl100k_base`, `o200k_base` (tiktoken)\n"
        "- Embeddings: `all-MiniLM-L6-v2`\n"
        "- Generation: `gpt2`, `distilgpt2`"
    )

PAGES[choice]()
