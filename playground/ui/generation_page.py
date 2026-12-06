"""Streamlit page for Experiment 3 - Text generation."""

from __future__ import annotations

import html
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from playground import generation as gen
from playground.models import get_generator
from playground.ui.style import BLUE, DARK, GRAY, learn_box, plotly_layout

DEFAULT_PROMPT = "Artificial intelligence will change the way we"
TOP_N_IN_CHART = 12


# --------------------------------------------------------------------------- #
# Chart: next-token probabilities
# --------------------------------------------------------------------------- #
def _probability_chart(tokenizer, dist: gen.SamplingDistribution, chosen_id: int | None = None) -> go.Figure:
    """Horizontal bars: the most likely next tokens after temperature.

    Blue  = token survives top-p / top-k (it can be sampled)
    Gray  = token was cut off (it can never be chosen)
    Black tick = the model's original probability at temperature 1
    """
    top = torch.topk(dist.temp_probs, TOP_N_IN_CHART)
    ids = top.indices.tolist()
    labels, seen = [], set()
    for tid in ids:
        label = f"'{gen.token_to_display(tokenizer, tid)}'"
        if label in seen:  # keep y labels unique
            label += f" (#{tid})"
        if tid == chosen_id:
            label += "  ◀ picked"
        seen.add(label)
        labels.append(label)

    temp = [float(dist.temp_probs[i]) for i in ids]
    raw = [float(dist.raw_probs[i]) for i in ids]
    final = [float(dist.final_probs[i]) for i in ids]
    kept = [bool(dist.keep_mask[i]) for i in ids]

    fig = go.Figure()
    for is_kept, name, color in [(True, "Kept - can be sampled", BLUE), (False, "Cut off by top-p / top-k", GRAY)]:
        idx = [j for j in range(len(ids)) if kept[j] == is_kept]
        if not idx:
            continue
        fig.add_bar(
            y=[labels[j] for j in idx],
            x=[temp[j] for j in idx],
            orientation="h",
            name=name,
            marker=dict(color=color, cornerradius=4),
            text=[f"{temp[j]:.1%}" if temp[j] >= 0.001 else "" for j in idx],
            textposition="outside",
            customdata=[[raw[j], final[j]] for j in idx],
            hovertemplate=(
                "<b>%{y}</b><br>after temperature: %{x:.2%}<br>"
                "original (T=1): %{customdata[0]:.2%}<br>"
                "final chance of being picked: %{customdata[1]:.2%}<extra></extra>"
            ),
        )
    fig.add_scatter(
        y=labels,
        x=raw,
        mode="markers",
        name="Original probability (T = 1)",
        marker=dict(symbol="line-ns", size=18, line=dict(width=3, color=DARK)),
        hovertemplate="<b>%{y}</b><br>original (T=1): %{x:.2%}<extra></extra>",
    )
    max_x = max(max(temp), max(raw))
    fig.update_layout(
        barmode="overlay",
        bargap=0.25,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        uniformtext_minsize=10,
    )
    fig.update_xaxes(title="probability of being the next token", tickformat=".0%", range=[0, max_x * 1.18])
    # categoryarray keeps the most likely token at the top
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1])
    return plotly_layout(fig, height=460)


def _show_distribution(tokenizer, dist: gen.SamplingDistribution, vocab: int) -> None:
    st.plotly_chart(_probability_chart(tokenizer, dist))
    n_kept = int(dist.keep_mask.sum())
    mass = float(dist.temp_probs[dist.keep_mask].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Tokens the model scored", f"{vocab:,}")
    c2.metric("Tokens kept (can be picked)", f"{n_kept:,}")
    c3.metric("Probability they cover", f"{mass:.1%}")
    st.caption(
        "The model gives **every** token in its vocabulary a probability; only the top "
        f"{TOP_N_IN_CHART} are drawn. Sampling then picks one *kept* token at random, weighted by "
        "its probability - so the longest blue bar is the most likely pick, **but not guaranteed**."
    )


def _render_output(tokenizer, prompt: str, new_ids: list[int]) -> str:
    """HTML box: the prompt in normal text, generated tokens highlighted, newest one darker."""
    older = gen.decode(tokenizer, new_ids[:-1])
    newest = gen.decode(tokenizer, new_ids[-1:])
    return (
        '<div style="white-space:pre-wrap;border:1px solid rgba(128,128,128,0.3);border-radius:8px;'
        f'padding:12px;font-size:1.1rem;min-height:3.5rem;">{html.escape(prompt)}'
        f'<span style="background:#cce3fd;color:#191919;">{html.escape(older)}</span>'
        f'<span style="background:#257de0;color:#ffffff;border-radius:3px;">{html.escape(newest)}</span></div>'
    )


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render() -> None:
    st.header("3️⃣ Text generation: predicting the next token")
    learn_box(
        "That an LLM generates text **one token at a time** by turning scores into **probabilities** "
        "and **sampling** from them - and how **Temperature**, **Top-p** and **max_new_tokens** shape the result.",
        "This is the final stage of the pipeline:\n\n"
        "Text → Tokens → Embeddings → Transformer → **Next-token probabilities → sample → repeat**.\n\n"
        "This repeat-and-append loop is called *autoregressive* generation.",
    )

    # ---------------------------------------------------------------- controls
    model_name = st.selectbox(
        "Model", list(gen.GENERATION_MODELS), format_func=gen.GENERATION_MODELS.get, index=0
    )
    prompt = st.text_area("Prompt", DEFAULT_PROMPT, height=80)
    st.caption("✏️ After editing, press **⌘ + Enter** (Mac) / **Ctrl + Enter** (Windows) or click outside the box - the chart below updates instantly.")

    c1, c2, c3 = st.columns(3)
    temperature = c1.slider(
        "Temperature", 0.0, 2.0, 0.7, 0.05,
        help="Low = safe & predictable, high = surprising & random. 0 = always pick the top token (greedy).",
    )
    top_p = c2.slider(
        "Top-p (nucleus)", 0.05, 1.0, 0.9, 0.05,
        help="Keep the smallest set of most-likely tokens whose probabilities add up to p. 1.0 = keep all.",
    )
    max_new_tokens = c3.slider(
        "max_new_tokens", 1, 100, 30, 1, help="How many tokens to generate at most (one token ≈ ¾ of a word)."
    )
    with st.expander("⚙️ Advanced (optional): Top-k and random seed"):
        top_k = st.number_input(
            "Top-k (0 = off)", 0, 1000, 0, 1,
            help="Keep only the k most likely tokens before applying top-p. 0 disables it.",
        )
        use_seed = st.checkbox("Use a fixed random seed (same settings → same output)", value=True)
        seed = int(st.number_input("Seed", 0, 2**31 - 1, 42, 1)) if use_seed else None

    st.info("👉 **Try it:** drag the **Temperature** or **Top-p** slider and watch chart A redraw - "
            "then press **▶️ Generate text live** in section C to watch the model write word by word.")

    tokenizer, model = get_generator(model_name)
    vocab = len(tokenizer)

    # Step-by-step state: reset whenever the prompt or model changes.
    state_key = (model_name, prompt)
    if st.session_state.get("gen_state_key") != state_key:
        st.session_state.gen_state_key = state_key
        st.session_state.step_ids = []
        st.session_state.step_history = []

    # --------------------------------------------- A. next-token probabilities
    st.subheader("A · What could come next? (one model step)")
    context_ids = gen.encode(tokenizer, prompt) + st.session_state.step_ids
    context_text = gen.decode(tokenizer, context_ids)
    st.markdown(f"**Text so far:** `{context_text[-300:] or '(empty)'}`")
    dist = gen.sampling_distribution(
        gen.next_token_logits(tokenizer, model, context_ids), temperature, top_p, int(top_k)
    )
    _show_distribution(tokenizer, dist, vocab)

    # ------------------------------------------------------ B. step by step
    st.subheader("B · Generate step by step")
    st.caption(
        "Click to sample **one** token from the chart above and append it. The chart then updates for the "
        "new text - this is exactly the loop an LLM runs, just slowed down."
    )
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("➕ Add one token", type="primary"):
        step_seed = None if seed is None else seed + len(st.session_state.step_ids)
        g = torch.Generator().manual_seed(step_seed) if step_seed is not None else None
        token_id = int(torch.multinomial(dist.final_probs, 1, generator=g))
        if token_id == tokenizer.eos_token_id:
            st.info(
                "The model picked the special *end-of-text* token - it 'decided' to stop here. "
                "Change the seed or temperature to continue."
            )
        else:
            st.session_state.step_ids.append(token_id)
            st.session_state.step_history.append(
                (gen.token_to_display(tokenizer, token_id), float(dist.final_probs[token_id]))
            )
            st.rerun()
    if b2.button("↺ Reset"):
        st.session_state.step_ids = []
        st.session_state.step_history = []
        st.rerun()
    if st.session_state.step_history:
        st.markdown("Tokens picked so far (with the probability they had when chosen):")
        chips = "".join(
            f'<span style="background:#cce3fd;color:#191919;border-radius:6px;padding:2px 6px;margin:2px;'
            f'display:inline-block;font-family:ui-monospace,Menlo,Consolas,monospace;">'
            f"{html.escape(t)} <small>({p:.0%})</small></span>"
            for t, p in st.session_state.step_history
        )
        st.markdown(f'<div style="line-height:2.1">{chips}</div>', unsafe_allow_html=True)

    # ----------------------------------------------------- C. live generation
    st.subheader("C · Watch the model write, live")
    st.caption(
        f"Runs the same loop automatically, up to {max_new_tokens} times. For every new token you'll see "
        "the probabilities it was picked from - the chosen token is marked **◀ picked**."
    )
    slow = st.toggle("🐢 Slow motion (easier to follow)", value=True)
    if st.button("▶️ Generate text live", type="primary"):
        text_box, status, chart_box = st.empty(), st.empty(), st.empty()
        prompt_len = len(gen.encode(tokenizer, prompt))
        steps: list[gen.GenerationStep] = []
        for i, (step, dist, ids) in enumerate(
            gen.generate_stream(tokenizer, model, prompt, max_new_tokens, temperature, top_p, int(top_k), seed),
            start=1,
        ):
            steps.append(step)
            text_box.markdown(_render_output(tokenizer, prompt, ids[prompt_len:]), unsafe_allow_html=True)
            if step.token_id == tokenizer.eos_token_id:
                status.info(f"Step {i}: the model picked the special *end-of-text* token, so it stopped.")
            else:
                bar_prob = float(dist.temp_probs[step.token_id])
                status.markdown(
                    f"**Step {i} / {max_new_tokens}:** picked `{step.token_text}`. Its bar shows "
                    f"**{bar_prob:.1%}**; after the gray (cut-off) tokens were removed and the "
                    f"{step.candidates_kept:,} remaining token(s) re-scaled to add up to 100%, "
                    f"its real chance was **{step.probability:.1%}**."
                )
            chart_box.plotly_chart(
                _probability_chart(tokenizer, dist, chosen_id=step.token_id), key=f"live_chart_{i}"
            )
            if slow:
                time.sleep(0.35)
        st.session_state.last_generation = (prompt, steps, gen.decode(tokenizer, ids))
        st.success("Done! Change Temperature or Top-p and press ▶️ again to compare.")

    if "last_generation" in st.session_state:
        last_prompt, steps, full_text = st.session_state.last_generation
        with st.expander(f"Table of all {len(steps)} sampling steps from the last run"):
            st.caption(f"Prompt: “{last_prompt}”")
            st.dataframe(
                pd.DataFrame(
                    {
                        "step": range(1, len(steps) + 1),
                        "token picked": [s.token_text for s in steps],
                        "its probability": [f"{s.probability:.1%}" for s in steps],
                        "tokens it was chosen from": [s.candidates_kept for s in steps],
                    }
                ),
                hide_index=True,
            )

    # ------------------------------------------------------- behind the scenes
    with st.expander("🔍 What's happening behind the scenes?"):
        st.markdown(
            f"""
**1. Logits.** The prompt is tokenized with GPT-2's own tokenizer (vocabulary of
{vocab:,} tokens) and passed through the transformer. The output is one raw score
(*logit*) per vocabulary token.

**2. Softmax → probabilities.** `p_i = exp(logit_i / T) / Σ_j exp(logit_j / T)`.
The numbers become positive and add up to 100%. The black tick in the chart is
this probability with **T = 1** (the model's "honest" opinion).

**3. Temperature (T)** divides the logits before softmax.
- **T < 1** sharpens the distribution → the favourite gets even more likely (focused, repetitive).
- **T > 1** flattens it → rare tokens get a real chance (creative, but can become nonsense).
- **T = 0** means *greedy*: always take the top token (no randomness at all).

**4. Top-p (nucleus sampling)** sorts tokens from most to least likely and keeps the
smallest group whose probabilities add up to *p*. Everything else (gray bars) is cut,
which removes the long tail of weird tokens. Top-k (optional) simply keeps the *k*
best tokens.

**5. Sampling.** One token is drawn at random from the kept tokens, weighted by
probability, then **appended to the text** - and the whole process repeats.
`max_new_tokens` is just the maximum number of repetitions.

**Why does GPT-2 sometimes ramble or repeat itself?** It is a small model from 2019
(124M parameters) trained only to continue internet text - it was never
instruction-tuned to answer questions like modern chat assistants. The *mechanism*,
however, is the same one used by today's largest LLMs.
"""
        )
