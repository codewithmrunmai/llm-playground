"""Streamlit page for Experiment 2 - Embeddings."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from playground import embeddings as emb
from playground.models import get_embedding_model
from playground.ui.style import BLUE, BLUE_RAMP, learn_box, plotly_layout


def _short(text: str, n: int = 32) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def render() -> None:
    st.header("2️⃣ Embeddings: turning meaning into numbers")
    learn_box(
        "How a pretrained model turns each sentence into a **vector of 384 numbers**, how "
        "**cosine similarity** measures closeness of meaning, and how **semantic search** works.",
        "After tokenization, every token ID is looked up in an **embedding table** and the "
        "transformer mixes them into context-aware vectors. A *sentence-embedding* model "
        "averages these into one vector per sentence.\n\n"
        "Text → Tokens → **Embeddings** → …",
    )

    # ------------------------------------------------------------------ input
    sentences_text = st.text_area(
        "Sentences (one per line) - try adding your own!",
        "\n".join(emb.DEFAULT_SENTENCES),
        height=190,
    )
    query = st.text_input("Search query (for semantic search)", emb.DEFAULT_QUERY)
    st.caption(
        "✏️ After editing the sentences press **⌘ + Enter** (Mac) / **Ctrl + Enter** (Windows); "
        "after editing the query press **Enter**. All the results below update instantly."
    )
    sentences = [s.strip() for s in sentences_text.splitlines() if s.strip()]
    if len(sentences) < 3:
        st.warning("Please enter at least 3 sentences.")
        return

    model = get_embedding_model()
    vectors = emb.embed(model, sentences)
    labels = [f"S{i + 1}" for i in range(len(sentences))]

    # -------------------------------------------------------- 1. the vectors
    st.subheader("Step 1 · Each sentence becomes a vector")
    st.markdown(
        f"Shape of the result: **{vectors.shape[0]} sentences × {vectors.shape[1]} numbers**. "
        "Here are the first 8 numbers of each vector - individually they mean nothing to a human; "
        "the meaning lives in the *pattern* across all 384."
    )
    preview = pd.DataFrame(np.round(vectors[:, :8], 3), columns=[f"d{i}" for i in range(8)])
    preview.insert(0, "sentence", [f"{l}: {_short(s, 40)}" for l, s in zip(labels, sentences)])
    st.dataframe(preview, hide_index=True)

    # ------------------------------------------------- 2. similarity heatmap
    st.subheader("Step 2 · Cosine similarity between every pair")
    st.caption(
        "Computed in the **full 384-dimensional space** - this is the trustworthy view. "
        "1.0 = same meaning direction, around 0 = unrelated. Darker = more similar."
    )
    sim = emb.cosine_similarity_matrix(vectors)
    axis_labels = [f"{l}: {_short(s, 26)}" for l, s in zip(labels, sentences)]
    heat = go.Figure(
        go.Heatmap(
            z=sim,
            x=labels,
            y=axis_labels,
            zmin=min(0.0, float(sim.min())),
            zmax=1.0,
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            texttemplate="%{z:.2f}",
            customdata=[[s for s in sentences] for _ in sentences],
            hovertemplate="%{y}<br>vs %{x}: %{customdata}<br>cosine similarity = %{z:.3f}<extra></extra>",
            colorbar=dict(title="cosine", thickness=12),
        )
    )
    heat.update_yaxes(autorange="reversed")
    st.plotly_chart(plotly_layout(heat, height=90 + 48 * len(sentences)))

    # --------------------------------------------------- 3. semantic search
    if query.strip():
        st.subheader("Step 3 · Semantic search")
        st.caption(
            "The query is embedded with the same model, then compared to every sentence. "
            "Notice that a good match does not need to share any words with the query."
        )
        q_vec = emb.embed(model, [query])[0]
        ranking = emb.rank_by_similarity(q_vec, vectors)
        st.dataframe(
            pd.DataFrame(
                {
                    "rank": range(1, len(ranking) + 1),
                    "sentence": [f"{labels[i]}: {sentences[i]}" for i, _ in ranking],
                    "similarity": [score for _, score in ranking],
                }
            ),
            hide_index=True,
            column_config={
                "similarity": st.column_config.ProgressColumn(
                    "cosine similarity", format="%.3f", min_value=-1.0, max_value=1.0
                )
            },
        )

    # ------------------------------------------------------------ 4. PCA map
    st.subheader("Step 4 · A rough 2-D map (PCA) - read with caution")
    coords, ratio = emb.pca_2d(vectors)
    kept = float(ratio.sum()) * 100
    st.warning(
        f"**This picture keeps only {kept:.0f}% of the variation between these sentences** "
        f"(x-axis {ratio[0] * 100:.0f}%, y-axis {ratio[1] * 100:.0f}%). "
        "We squashed 384 dimensions into 2, so:\n"
        "- Points that look close **may not be similar** - they may differ along a dimension we threw away.\n"
        "- The axes have **no fixed meaning**, and they change whenever you add or remove a sentence.\n"
        "- Treat any groups you see as **hints, not proof**. Check the similarity scores above "
        "(Step 2) - those are computed on the full vectors."
    )
    scatter = go.Figure(
        go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            text=labels,
            textposition="top center",
            marker=dict(size=12, color=BLUE, line=dict(width=2, color="white")),
            customdata=sentences,
            hovertemplate="%{text}: %{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    scatter.update_xaxes(title=f"PCA axis 1 ({ratio[0] * 100:.0f}% of variation)")
    scatter.update_yaxes(title=f"PCA axis 2 ({ratio[1] * 100:.0f}% of variation)", showgrid=True,
                         gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(plotly_layout(scatter, height=420))
    st.caption("Hover over a point to see its sentence.")

    # ------------------------------------------------------- behind the scenes
    with st.expander("🔍 What's happening behind the scenes?"):
        st.markdown(
            """
**The model.** `all-MiniLM-L6-v2` is a small (22M parameter) transformer, pretrained by
its authors on over a billion sentence pairs so that sentences with similar meaning end up
with similar vectors. We only *use* it - no training happens here.

**From sentence to vector.**
1. The sentence is tokenized (Experiment 1!).
2. Each token ID picks a row from an *embedding table*.
3. 6 transformer layers let every token "look at" the others, producing context-aware vectors.
4. These token vectors are averaged into **one 384-number vector** for the whole sentence.

**Cosine similarity** measures the angle between two vectors:
`cos(a, b) = (a · b) / (|a| × |b|)`. It ignores vector length and only compares direction.

**PCA (Principal Component Analysis)** finds the 2 directions in which *these particular
sentences* spread out the most and drops all other directions. It is great for a quick look,
but it is a lossy projection: the "% of variation" above tells you how much was kept. For
decisions (search, clustering, recommendations) always use the full vectors.

**Where is this used?** Semantic search, retrieval-augmented generation (RAG),
recommendations, duplicate detection, clustering.
"""
        )
