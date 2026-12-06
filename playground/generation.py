"""
Experiment 3 - Text generation (pure logic, no UI code).

A language model like GPT-2 does exactly one thing: given some text, it outputs
a score (a *logit*) for every token in its vocabulary saying how likely that
token is to come next. Generating text is just this loop:

    1. tokenize the text so far
    2. run the model  -> one logit per vocabulary token (50,257 for GPT-2)
    3. turn logits into probabilities (softmax), reshaped by *temperature*
    4. optionally keep only the most likely tokens (*top-k*, *top-p*)
    5. randomly pick one token according to those probabilities (*sampling*)
    6. append it to the text and go back to step 1

We write this loop ourselves (instead of calling ``model.generate``) so that the
chart in the app uses *exactly* the same maths as the actual generation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from playground.tokenization import bytes_to_display

# Models students can choose from. GPT-2 is the default (matches the slides).
GENERATION_MODELS: dict[str, str] = {
    "gpt2": "GPT-2 (124M parameters) - default",
    "distilgpt2": "DistilGPT2 (82M parameters) - smaller & faster",
}
DEFAULT_MODEL = "gpt2"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_generator(name: str = DEFAULT_MODEL):
    """Download (first time only) and load a pretrained causal language model.

    Returns ``(tokenizer, model)``. Everything runs on the CPU for portability.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    model.to("cpu")
    model.eval()  # inference mode: no training, no dropout
    return tokenizer, model


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """GPT-2's byte <-> character table.

    GPT-2 is a byte-level BPE tokenizer. To store byte tokens as readable strings
    in its vocabulary file, each of the 256 possible bytes is mapped to a printable
    Unicode character (e.g. the space byte 0x20 becomes "Ġ"). This rebuilds that
    standard table in reverse so we can recover the real bytes of any token.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars)}


_UNICODE_TO_BYTE = _gpt2_unicode_to_byte()


def token_to_display(tokenizer, token_id: int) -> str:
    """Human-readable text for a single GPT-2 token (spaces shown as "·")."""
    if token_id in tokenizer.all_special_ids:
        return tokenizer.convert_ids_to_tokens(token_id)  # e.g. "<|endoftext|>"
    token_str = tokenizer.convert_ids_to_tokens(token_id)  # e.g. "Ġlearning"
    raw = bytes(_UNICODE_TO_BYTE[ch] for ch in token_str)
    return bytes_to_display(raw)[0]


# --------------------------------------------------------------------------- #
# Step 2: the model's raw scores
# --------------------------------------------------------------------------- #
def encode(tokenizer, text: str) -> list[int]:
    """Text -> list of GPT-2 token IDs."""
    return tokenizer.encode(text)


def decode(tokenizer, ids: list[int]) -> str:
    """List of GPT-2 token IDs -> text (special tokens such as <|endoftext|> hidden)."""
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


@torch.no_grad()
def next_token_logits(tokenizer, model, ids: list[int]) -> torch.Tensor:
    """Run the model once and return the logits for the NEXT token (shape: [vocab]).

    ``ids`` are the token IDs of the text so far. We pass IDs (not text) so the
    model sees exactly the tokens that were generated, step after step.
    """
    if not ids:  # empty prompt: start from GPT-2's special start-of-text token
        ids = [tokenizer.bos_token_id]
    # GPT-2 can only look at 1024 tokens at once (its "context window").
    ids = ids[-model.config.n_positions :]
    logits = model(torch.tensor([ids])).logits  # shape: [batch=1, sequence_length, vocab]
    return logits[0, -1, :].float()  # we only care about the last position


# --------------------------------------------------------------------------- #
# Steps 3-4: logits -> probabilities -> filtered probabilities
# --------------------------------------------------------------------------- #
@dataclass
class SamplingDistribution:
    """Every intermediate probability vector, so the UI can visualise each step."""

    raw_probs: torch.Tensor  # softmax(logits)            - temperature = 1
    temp_probs: torch.Tensor  # softmax(logits / T)        - after temperature
    keep_mask: torch.Tensor  # True where top-k / top-p kept the token
    final_probs: torch.Tensor  # temp_probs restricted to kept tokens, re-normalised


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """softmax(logits / T).

    * T < 1  -> sharper: the favourite token becomes even more likely
    * T = 1  -> the model's original probabilities
    * T > 1  -> flatter: unlikely tokens get a better chance (more "creative")
    * T = 0  -> special case "greedy": always take the single most likely token
    """
    if temperature <= 1e-5:
        probs = torch.zeros_like(logits)
        probs[torch.argmax(logits)] = 1.0
        return probs
    return torch.softmax(logits / temperature, dim=-1)


def top_k_mask(probs: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep only the ``top_k`` most likely tokens. ``top_k=0`` means "keep all"."""
    if top_k <= 0 or top_k >= probs.numel():
        return torch.ones_like(probs, dtype=torch.bool)
    threshold = torch.topk(probs, top_k).values[-1]
    return probs >= threshold


def top_p_mask(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus (top-p) filtering.

    Sort tokens from most to least likely and keep the *smallest* group whose
    probabilities add up to at least ``top_p``. The most likely token is always
    kept. ``top_p=1.0`` keeps everything.
    """
    if top_p >= 1.0:
        return torch.ones_like(probs, dtype=torch.bool)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Probability mass of all tokens *before* this one in the sorted list.
    mass_before = cumulative - sorted_probs
    keep_sorted = mass_before < top_p
    keep_sorted[0] = True
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask[sorted_idx[keep_sorted]] = True
    return mask


def sampling_distribution(
    logits: torch.Tensor, temperature: float, top_p: float, top_k: int = 0
) -> SamplingDistribution:
    """Apply temperature, then top-k (optional), then top-p - same order as Hugging Face."""
    raw = torch.softmax(logits, dim=-1)
    temp = apply_temperature(logits, temperature)

    mask = top_k_mask(temp, top_k)
    after_k = torch.where(mask, temp, torch.zeros_like(temp))
    after_k = after_k / after_k.sum()

    mask = mask & top_p_mask(after_k, top_p)
    final = torch.where(mask, temp, torch.zeros_like(temp))
    final = final / final.sum()
    return SamplingDistribution(raw, temp, mask, final)


# --------------------------------------------------------------------------- #
# Step 5: sampling
# --------------------------------------------------------------------------- #
@dataclass
class GenerationStep:
    token_id: int
    token_text: str  # display form of the chosen token
    probability: float  # its probability in the final (filtered) distribution
    candidates_kept: int  # how many tokens survived top-k / top-p


def generate_stream(
    tokenizer,
    model,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 0,
    seed: int | None = None,
):
    """The autoregressive loop, one step at a time.

    This is a Python *generator*: every time a token is chosen it immediately
    ``yield``s ``(step, dist, ids)`` so the app can draw it live, where
      * step - the token that was picked and its probability
      * dist - the full probability distribution it was picked from
      * ids  - all token IDs so far (prompt + generated), including this one
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    ids = encode(tokenizer, prompt)
    for _ in range(max_new_tokens):
        # 1-4: run the model, apply temperature / top-k / top-p
        dist = sampling_distribution(next_token_logits(tokenizer, model, ids), temperature, top_p, top_k)
        # 5: sample one token
        token_id = int(torch.multinomial(dist.final_probs, num_samples=1, generator=generator))
        step = GenerationStep(
            token_id=token_id,
            token_text=token_to_display(tokenizer, token_id),
            probability=float(dist.final_probs[token_id]),
            candidates_kept=int(dist.keep_mask.sum()),
        )
        if token_id == tokenizer.eos_token_id:  # the model says "end of text"
            yield step, dist, ids
            return
        ids = ids + [token_id]  # 6: feed the chosen token back in - that's the loop!
        yield step, dist, ids


def generate_text(
    tokenizer,
    model,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 0,
    seed: int | None = None,
) -> tuple[str, list[GenerationStep]]:
    """Generate the whole continuation at once (no live updates).

    Returns the full text (prompt + continuation) and the list of steps taken.
    """
    ids = encode(tokenizer, prompt)
    steps: list[GenerationStep] = []
    for step, _dist, ids in generate_stream(
        tokenizer, model, prompt, max_new_tokens, temperature, top_p, top_k, seed
    ):
        steps.append(step)
    return decode(tokenizer, ids), steps
