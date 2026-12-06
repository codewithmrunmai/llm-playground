# 🧪 Tiny LLM Playground

A beginner-friendly, **fully local** web app for exploring how Large Language Models work.
It has three hands-on experiments:

| # | Experiment | What you'll see | Model (free, pretrained) |
|---|------------|-----------------|--------------------------|
| 1 | **Tokenization** | How text is split into tokens and IDs. `cl100k_base` vs `o200k_base`, and why **Hindi needs more tokens than English** | `tiktoken` encodings |
| 2 | **Embeddings** | Sentences become 384-number vectors: cosine similarity, semantic search, and a 2-D PCA map with its limits explained | `all-MiniLM-L6-v2` |
| 3 | **Text Generation** | GPT-2 predicting the next token, with live probability charts for **Temperature**, **Top-p** and **max_new_tokens** | `gpt2` (default), `distilgpt2` (optional) |

✅ No API keys &nbsp; ✅ No paid services &nbsp; ✅ No GPU needed &nbsp; ✅ No model training &nbsp; ✅ Runs on macOS and Windows

---

## 1. Requirements

- **Python 3.10, 3.11, 3.12 or 3.13** ([download](https://www.python.org/downloads/))
- About **2 GB of free disk space** (Python libraries plus about 700 MB of models)
- An **internet connection the first time** you run it (to download libraries and models). After that it works offline.
- Any reasonably modern laptop. Everything runs on the CPU.

Check your Python version:

```bash
# macOS
python3 --version

# Windows
py --version        # or: python --version
```

> **Windows users:** when installing Python, tick **"Add python.exe to PATH"** on the first installer screen.

---

## 2. Installation

You can use the helper scripts (easiest) or type the commands yourself (recommended if you want to learn what's happening).

### Option A: one-click scripts

**macOS:** open *Terminal*, go to the project folder and run:

```bash
bash setup_mac.sh     # one time only, takes a few minutes
bash run_mac.sh       # every time you want to start the app
```

**Windows:** in File Explorer, double-click **`setup_windows.bat`** (one time only), then double-click **`run_windows.bat`** to start the app.

### Option B: step by step

**macOS (Terminal):**

```bash
cd path/to/tiny_llm_playground          # 1. go to the project folder
python3 -m venv .venv                   # 2. create a private Python environment
source .venv/bin/activate               # 3. activate it (your prompt now starts with (.venv))
pip install --upgrade pip
pip install -r requirements.txt         # 4. install the libraries
streamlit run app.py                    # 5. start the app
```

**Windows (Command Prompt):**

```bat
cd path\to\tiny_llm_playground
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

**Windows (PowerShell):** same as above, but activate with:

```powershell
.venv\Scripts\Activate.ps1
```

Your browser opens at **http://localhost:8501**. If it doesn't, open that address yourself.
To stop the app, press **Ctrl + C** in the terminal.

> **Next time:** you only need to activate the environment (step 3) and run `streamlit run app.py`.

### First run: model downloads

When you first open each experiment, its model is downloaded and cached automatically:

| Model | Size | Cached in |
|-------|------|-----------|
| `cl100k_base`, `o200k_base` tokenizers | ~5 MB | tiktoken cache (temp folder) |
| `all-MiniLM-L6-v2` | ~90 MB | `~/.cache/huggingface` (Mac) / `C:\Users\<you>\.cache\huggingface` (Windows) |
| `gpt2` | ~550 MB | same as above |
| `distilgpt2` (only if selected) | ~350 MB | same as above |

You'll see a "Loading..." spinner during the download. Later runs start in seconds.

---

## 3. Using the playground

Choose an experiment in the **sidebar**. Everything is interactive:

- **Sliders, dropdowns and buttons** update the page immediately.
- **Text boxes** update when you press **⌘ + Enter** (Mac) / **Ctrl + Enter** (Windows) or click outside the box. Single-line boxes update on **Enter**. This is how Streamlit works: typing on its own doesn't refresh the page.

Each page has:

- 🎯 **What you'll learn**: the goal of the experiment
- 📚 **Connection to theory**: where this step sits in the LLM pipeline
- 🔍 **What's happening behind the scenes?**: an expandable explanation at the bottom

The big picture the three experiments follow:

```
Text ──► 1. Tokens & IDs ──► 2. Embeddings ──► Transformer ──► 3. Next-token probabilities ──► sample ──► repeat ↺
```

### Things to try

**Tokenization**
- Pick the *Hindi sentence* example. Compare the token counts, and spot the red dashed boxes (tokens holding only *part* of a character) in `cl100k_base`.
- Look at the **English vs Hindi** table: the same meaning costs several times more tokens in `cl100k_base`, and much less in `o200k_base`.
- Open *Show token IDs* to see the integers the model actually receives.

**Embeddings**
- Add your own sentence and see where it lands in the similarity heatmap.
- The default query *"An animal resting on furniture"* shares **no words** with the cat and kitten sentences, yet they rank at the top. That is semantic search.
- Read the PCA warning. Add or remove a sentence and watch the 2-D map rearrange, even though the similarity scores between the other sentences don't change.

**Text Generation**
- Set **Temperature** to 0.1, then 1.5, and watch the bars sharpen or flatten. The black tick marks the model's original (T = 1) probability.
- Lower **Top-p** and watch more bars turn gray (cut off).
- Click **➕ Add one token** a few times to run the generation loop by hand.
- Press **▶️ Generate text live** and watch the model write token by token. For every step, the chart shows the probabilities the token was picked from, with the winner marked **◀ picked**. Run it again with Temperature 0.2 and then 1.5 to compare.
- Set Temperature to **0** (greedy) and generate. The same prompt always gives the same text.

---

## 4. Running the tests (optional)

```bash
# with the virtual environment activated
pytest -q
```

The tests check the tokenizer round-trip (English and Hindi), the top-p/top-k/temperature maths, GPT-2 generation, embeddings and PCA. Expected result: `18 passed`.

---

## 5. Project structure

```
tiny_llm_playground/
├── app.py                        # Entry point: page setup, sidebar, Home page
├── playground/
│   ├── tokenization.py           # Logic: tiktoken encodings, byte display, English/Hindi comparison
│   ├── embeddings.py             # Logic: embed, cosine similarity, semantic search, PCA (numpy)
│   ├── generation.py             # Logic: logits → temperature → top-k/top-p → sampling loop
│   ├── models.py                 # Cached model loading (each model is loaded once)
│   └── ui/
│       ├── style.py              # Shared colours, token "chips", intro boxes
│       ├── tokenization_page.py  # Page for Experiment 1
│       ├── embeddings_page.py    # Page for Experiment 2
│       └── generation_page.py    # Page for Experiment 3
├── tests/test_core.py            # Automated tests
├── requirements.txt              # Python libraries
├── setup_mac.sh / run_mac.sh     # macOS helper scripts
└── setup_windows.bat / run_windows.bat   # Windows helper scripts
```

The **logic** modules (`playground/*.py`) contain no UI code, so you can read them on their own or import them in a notebook:

```python
from playground import generation as gen
tok, model = gen.load_generator("gpt2")
print(gen.generate_text(tok, model, "Once upon a time", max_new_tokens=20, seed=1)[0])
```

> **Note:** the generation loop (logits → temperature → top-k → top-p → sample) is written by hand in `playground/generation.py` rather than calling `model.generate()`. That way the probability chart uses exactly the same maths as the real generation.

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `python3`/`py` not found | Install Python from python.org. On Windows, re-run the installer and tick **Add python.exe to PATH**. |
| PowerShell: *"running scripts is disabled on this system"* | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt with `activate.bat`. |
| `streamlit: command not found` | The virtual environment isn't active. Run the activate command again (step 3). You can also use `python -m streamlit run app.py`. |
| `torch` fails to install | Check that you're on 64-bit Python 3.10–3.13 (`python -c "import struct; print(struct.calcsize('P')*8)"` should print `64`). Then run `pip install --upgrade pip` and try again. |
| Windows: `OSError ... fbgemm.dll` or a DLL error when importing torch | Install the [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) and restart. |
| First load is slow or seems stuck | The model is downloading (up to ~550 MB). Watch the terminal for progress. |
| Download fails behind a corporate proxy or firewall | Set `HTTPS_PROXY`, or download once on another network. The models are cached afterwards. |
| `Port 8501 is already in use` | Run `streamlit run app.py --server.port 8502`. |
| Text generation is slow | Choose **DistilGPT2** in the model dropdown, or lower `max_new_tokens`. |

---

## 7. Mini glossary

- **Token**: a small piece of text (a word, part of a word, or even part of a character) that the model treats as one unit.
- **Vocabulary**: the fixed list of all tokens a tokenizer knows. Each one has an integer **ID**.
- **BPE (Byte-Pair Encoding)**: builds a vocabulary by repeatedly merging the most frequent pairs of bytes or tokens.
- **Embedding**: a vector of numbers that represents meaning. Similar meaning gives a similar direction.
- **Cosine similarity**: the cosine of the angle between two vectors (1 = same direction, 0 = unrelated).
- **PCA**: a way to squash many dimensions into a few. Useful for pictures, but it loses information.
- **Logit**: the model's raw score for a token, before it becomes a probability.
- **Softmax**: turns logits into probabilities that add up to 1.
- **Temperature**: makes the probability distribution sharper (< 1) or flatter (> 1).
- **Top-p (nucleus) sampling**: keep only the smallest set of tokens whose probabilities add up to *p*.
- **Top-k**: keep only the *k* most likely tokens.
- **Autoregressive generation**: generate one token, append it, and repeat.

---

## Credits

Built with [Streamlit](https://streamlit.io), [tiktoken](https://github.com/openai/tiktoken), [Hugging Face Transformers](https://huggingface.co/docs/transformers), [Sentence-Transformers](https://www.sbert.net) and [Plotly](https://plotly.com/python/). Models: GPT-2 and DistilGPT2 (OpenAI / Hugging Face), all-MiniLM-L6-v2 (sentence-transformers).
