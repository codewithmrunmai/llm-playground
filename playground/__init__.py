"""
Tiny LLM Playground - core package.

The package is split into two layers so beginners can read each part on its own:

* ``playground/tokenization.py``, ``embeddings.py``, ``generation.py``
    Pure Python "logic" modules. They know nothing about the web UI, which makes
    them easy to read, test (see ``tests/``) and reuse in a notebook.

* ``playground/ui/``
    Streamlit "page" modules. They only draw widgets and charts and call the
    logic modules above.
"""
