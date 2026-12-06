"""
Cached model loaders for the Streamlit app.

Loading a neural network from disk takes a few seconds. Streamlit re-runs the
whole script every time you click a button, so without caching we would reload
the model on every click. ``@st.cache_resource`` keeps ONE loaded copy in memory
and hands it back instantly on later runs.

The first time each model is used it is downloaded from the Hugging Face Hub
(free, no account or API key needed) and stored in your local cache folder
(``~/.cache/huggingface`` on Mac, ``C:\\Users\\<you>\\.cache\\huggingface`` on Windows).
"""

from __future__ import annotations

import streamlit as st

from playground import embeddings, generation


@st.cache_resource(show_spinner="Loading the embedding model (first time downloads ~90 MB)...")
def get_embedding_model():
    return embeddings.load_embedding_model()


@st.cache_resource(show_spinner="Loading the language model (first time downloads ~350-550 MB)...")
def get_generator(name: str):
    return generation.load_generator(name)
