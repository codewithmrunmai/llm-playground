"""
Shared visual helpers: chart colours and small reusable UI blocks.

Colours come from one small, colour-blind-checked palette so every chart in the
app looks consistent.
"""

from __future__ import annotations

import html

import streamlit as st

# Chart colours
BLUE = "#257de0"  # main data colour ("kept" / primary series)
GRAY = "#b3b3b3"  # de-emphasised data ("cut off" tokens)
DARK = "#191919"  # reference markers / text
# Single-hue sequential ramp (light -> dark) for the similarity heatmap.
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Background colours for token "chips". They only separate neighbouring tokens
# visually; the colour itself carries no meaning.
CHIP_COLORS = ["#cce3fd", "#fde2cf", "#c8f1e5", "#fbe8b3", "#f9d5e5", "#ddd6fa"]


def token_chips(tokens: list[tuple[str, bool]]) -> str:
    """HTML for a row of token chips. Each item is ``(display_text, is_partial)``.

    Partial-byte tokens get a dashed border so students can spot them.
    """
    parts = []
    for i, (text, partial) in enumerate(tokens):
        bg = CHIP_COLORS[i % len(CHIP_COLORS)]
        border = "2px dashed #c0392b" if partial else "1px solid rgba(0,0,0,0.12)"
        title = "Partial character: only some of the UTF-8 bytes" if partial else f"Token {i + 1}"
        parts.append(
            f'<span title="{title}" style="background:{bg};color:#191919;border:{border};'
            f"border-radius:6px;padding:2px 6px;margin:2px;display:inline-block;"
            f'font-family:ui-monospace,Menlo,Consolas,monospace;font-size:0.95rem;">'
            f"{html.escape(text)}</span>"
        )
    return '<div style="line-height:2.1;">' + "".join(parts) + "</div>"


def learn_box(what_you_learn: str, theory: str) -> None:
    """Standard intro block shown at the top of every experiment page."""
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**🎯 What you'll learn**\n\n{what_you_learn}")
    with col2:
        st.success(f"**📚 Connection to theory**\n\n{theory}")


def plotly_layout(fig, height: int = 380):
    """Clean, recessive axes and grid shared by every chart."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig
