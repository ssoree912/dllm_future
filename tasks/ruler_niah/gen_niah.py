"""Self-contained RULER-style NIAH-single generator for a long-context diagnostic.

Faithful to RULER ``niah_single``: a long, redundant "haystack" of benign filler
sentences with a single "needle" sentence inserted at a controlled depth, followed by
a question whose answer is the needle's magic number.

The generator is deterministic given a seed, uses the *target model's* tokenizer to hit a
token budget exactly (LLaDA has ``max_sequence_length=4096``), and records the needle's
token span so the eviction cache / analysis can measure needle-retention directly.

Run as a CLI (writes ``<out>/niah_<ctx>_<n>.jsonl`` + ``<out>/niah_<ctx>_<n>.meta.json``),
or import ``build_dataset`` / ``build_sample`` for tests (inject a fake tokenizer).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

# The needle template. The prefix up to (and including) "is" is CONSTANT across samples,
# so the runtime cache can locate the needle span by matching this marker subsequence.
NEEDLE_MARKER: str = "The special magic"
NEEDLE_TEMPLATE: str = "The special magic {word} number is {number}."
QUESTION_TEMPLATE: str = (
    "\n\nWhat is the special magic {word} number mentioned in the text above? "
    "Answer with the number only.\nAnswer:"
)
PREAMBLE: str = (
    "Some special magic numbers are hidden in the following text. Read it carefully; "
    "you will be asked about one of them.\n\n"
)

# Benign filler sentences (the haystack). Repeated + shuffled to fill the context.
FILLER_SENTENCES: tuple[str, ...] = (
    "The grass is green and the sky is blue on a calm afternoon.",
    "A gentle breeze moved slowly across the quiet open field.",
    "Water flows downhill and gathers in the low parts of the valley.",
    "The old library kept many books arranged neatly on wooden shelves.",
    "Birds sang softly in the trees while the morning light spread out.",
    "The train left the station exactly on time as it always did.",
    "Children played near the fountain in the middle of the town square.",
    "The baker prepared fresh bread early before the shops had opened.",
    "Clouds drifted across the horizon without any particular hurry.",
    "The river wound through the hills toward the distant grey sea.",
)

# Candidate magic words and a number range for the needle.
MAGIC_WORDS: tuple[str, ...] = (
    "amber", "cobalt", "crimson", "emerald", "golden", "indigo",
    "ivory", "scarlet", "silver", "violet",
)
NUMBER_LOW: int = 1_000_000
NUMBER_HIGH: int = 9_999_999


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


@dataclass(frozen=True)
class NiahSample:
    sample_id: str
    prompt: str
    question: str
    answer: str
    word: str
    needle_text: str
    depth: float
    needle_char_span: tuple[int, int]
    needle_token_span: tuple[int, int]
    prompt_token_len: int

    def to_json(self) -> dict:
        return {
            "sample_id": self.sample_id,
            # `input` is the full text the task will render via doc_to_text.
            "input": self.prompt,
            "question": self.question,
            "answer": self.answer,
            "word": self.word,
            "needle_text": self.needle_text,
            "depth": self.depth,
            "needle_char_span": list(self.needle_char_span),
            "needle_token_span": list(self.needle_token_span),
            "prompt_token_len": self.prompt_token_len,
        }


def _token_len(tokenizer: Tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_sample(
    *,
    sample_id: str,
    tokenizer: Tokenizer,
    target_ctx: int,
    depth: float,
    rng: random.Random,
    answer_reserve: int = 64,
) -> NiahSample:
    """Build one NIAH sample whose prompt is ~``target_ctx`` tokens with the needle at
    the requested ``depth`` (fraction of the haystack before the needle)."""
    word = rng.choice(MAGIC_WORDS)
    number = rng.randint(NUMBER_LOW, NUMBER_HIGH)
    needle_text = NEEDLE_TEMPLATE.format(word=word, number=number)
    question = QUESTION_TEMPLATE.format(word=word)

    # Budget for haystack tokens = target - preamble - needle - question - answer slack.
    fixed = (
        _token_len(tokenizer, PREAMBLE)
        + _token_len(tokenizer, " " + needle_text)
        + _token_len(tokenizer, question)
        + answer_reserve
    )
    haystack_budget = max(0, target_ctx - fixed)

    # Grow the haystack sentence-by-sentence until we reach the budget.
    haystack_sentences: list[str] = []
    acc = 0
    idx = 0
    while acc < haystack_budget:
        sent = FILLER_SENTENCES[idx % len(FILLER_SENTENCES)]
        haystack_sentences.append(sent)
        acc += _token_len(tokenizer, " " + sent)
        idx += 1

    # Insert the needle at the requested depth (by sentence index).
    n = len(haystack_sentences)
    insert_at = min(n, max(0, round(depth * n)))
    before = " ".join(haystack_sentences[:insert_at])
    after = " ".join(haystack_sentences[insert_at:])

    # Assemble prompt and compute the needle char span precisely.
    parts_before = PREAMBLE + before
    if before:
        parts_before += " "
    needle_char_start = len(parts_before)
    body = parts_before + needle_text
    needle_char_end = len(body)
    if after:
        body += " " + after
    prompt = body + question

    # Needle token span: tokens of everything-before-needle vs everything-through-needle.
    tok_before = _token_len(tokenizer, prompt[:needle_char_start])
    tok_through = _token_len(tokenizer, prompt[:needle_char_end])
    needle_token_span = (tok_before, tok_through)
    prompt_token_len = _token_len(tokenizer, prompt)

    return NiahSample(
        sample_id=sample_id,
        prompt=prompt,
        question=question,
        answer=str(number),
        word=word,
        needle_text=needle_text,
        depth=depth,
        needle_char_span=(needle_char_start, needle_char_end),
        needle_token_span=needle_token_span,
        prompt_token_len=prompt_token_len,
    )


def build_dataset(
    *,
    tokenizer: Tokenizer,
    target_ctx: int,
    num_samples: int,
    seed: int = 0,
    depths: Sequence[float] = (0.1, 0.5, 0.9),
) -> list[NiahSample]:
    rng = random.Random(seed)
    samples: list[NiahSample] = []
    for i in range(num_samples):
        depth = depths[i % len(depths)]
        samples.append(
            build_sample(
                sample_id=f"niah-{target_ctx}-{i:04d}",
                tokenizer=tokenizer,
                target_ctx=target_ctx,
                depth=depth,
                rng=rng,
            )
        )
    return samples


def marker_token_ids(tokenizer: Tokenizer) -> list[int]:
    """Token ids of the constant needle marker phrase, for the runtime needle locator.

    Encoded WITH a leading space, since the marker always follows other text in-prompt.
    """
    return tokenizer.encode(" " + NEEDLE_MARKER, add_special_tokens=False)


def _load_tokenizer(model_path: str) -> Tokenizer:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Generate a RULER-style NIAH-single dataset.")
    p.add_argument("--model-path", required=True, help="tokenizer source (LLaDA)")
    p.add_argument("--ctx", type=int, default=4096, help="target prompt token length")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    args = p.parse_args()

    tokenizer = _load_tokenizer(args.model_path)
    samples = build_dataset(
        tokenizer=tokenizer,
        target_ctx=args.ctx,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"niah_{args.ctx}_{args.num_samples}"
    jsonl_path = args.out / f"{stem}.jsonl"
    with jsonl_path.open("w") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_json()) + "\n")

    lens = [s.prompt_token_len for s in samples]
    meta = {
        "schema": "ruler_niah_v1",
        "target_ctx": args.ctx,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "needle_marker": NEEDLE_MARKER,
        "marker_token_ids": marker_token_ids(tokenizer),
        "prompt_token_len_min": min(lens),
        "prompt_token_len_max": max(lens),
        "prompt_token_len_mean": sum(lens) / len(lens),
    }
    meta_path = args.out / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    print(json.dumps({"jsonl": str(jsonl_path), "meta": str(meta_path), **meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
