#!/usr/bin/env python3
"""
score_claude.py — Score unscored words via Claude API (VAD: valence/arousal/dominance).

Usage:
    python score_claude.py
    python score_claude.py --input output/unscored_words.txt --model claude-haiku-4-5-20251001 -j 10
    python score_claude.py --model claude-sonnet-4-6 --batch-size 100 -j 3
"""

import argparse
import asyncio
import csv
import io
import logging
import sys
from pathlib import Path

try:
    import anthropic
    from tqdm.asyncio import tqdm as atqdm
    from tqdm import tqdm
except ImportError:
    print("Missing dependencies. Run: pip install anthropic tqdm")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_BATCH_SIZE = 200
DEFAULT_CONCURRENCY = 5

SYSTEM_PROMPT = (
    "You are a psycholinguistics expert. Score words on valence, arousal, and dominance "
    "using 0.0–1.0 scales (NRC VAD convention). "
    "Respond ONLY with CSV, no header, no explanation. Format: word,valence,arousal,dominance"
)

USER_PROMPT_TEMPLATE = (
    "Score each word below. Return exactly one CSV line per word: word,valence,arousal,dominance\n\n"
    "{words}"
)


def build_prompt(words: list[str]) -> str:
    return USER_PROMPT_TEMPLATE.format(words="\n".join(words))


def parse_csv_response(text: str, expected_words: set[str]) -> tuple[list, list[str]]:
    """Parse Claude's CSV response. Returns (scored_rows, failed_words)."""
    scored = []
    seen = set()

    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parts = line.split(",")
            if len(parts) < 4:
                continue
            word = parts[0].strip().lower()
            v, a, d = float(parts[1]), float(parts[2]), float(parts[3])
            if not (0.0 <= v <= 1.0 and 0.0 <= a <= 1.0 and 0.0 <= d <= 1.0):
                log.debug("Out-of-range values for '%s', skipping", word)
                continue
            if word in expected_words and word not in seen:
                scored.append((word, v, a, d))
                seen.add(word)
        except (ValueError, IndexError):
            continue

    failed = [w for w in expected_words if w not in seen]
    return scored, failed


async def score_batch(
    client: anthropic.AsyncAnthropic,
    words: list[str],
    model: str,
    semaphore: asyncio.Semaphore,
    progress_bar: tqdm,
    token_counter: dict,
) -> tuple[list, list[str]]:
    async with semaphore:
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=DEFAULT_BATCH_SIZE * 30,  # ~30 tokens per word max
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(words)}],
            )
            token_counter["input"] += response.usage.input_tokens
            token_counter["output"] += response.usage.output_tokens

            text = response.content[0].text
            scored, failed = parse_csv_response(text, set(words))

            log.info(
                "Batch done: %d/%d scored, %d failed | tokens in=%d out=%d",
                len(scored), len(words), len(failed),
                response.usage.input_tokens, response.usage.output_tokens,
            )
            return scored, failed

        except anthropic.APIError as e:
            log.error("API error for batch of %d words: %s", len(words), e)
            return [], words
        finally:
            progress_bar.update(len(words))


async def run(
    words: list[str],
    model: str,
    concurrency: int,
    batch_size: int,
) -> tuple[list, list[str]]:
    batches = [words[i : i + batch_size] for i in range(0, len(words), batch_size)]
    log.info(
        "Scoring %d words in %d batches (batch_size=%d, concurrency=%d, model=%s)",
        len(words), len(batches), batch_size, concurrency, model,
    )

    client = anthropic.AsyncAnthropic()
    semaphore = asyncio.Semaphore(concurrency)
    token_counter = {"input": 0, "output": 0}

    all_scored: list = []
    all_failed: list[str] = []

    with tqdm(total=len(words), desc="Scoring via Claude", unit="word") as pbar:
        tasks = [
            score_batch(client, batch, model, semaphore, pbar, token_counter)
            for batch in batches
        ]
        results = await asyncio.gather(*tasks)

    for scored, failed in results:
        all_scored.extend(scored)
        all_failed.extend(failed)

    log.info(
        "Total tokens used: input=%d output=%d",
        token_counter["input"], token_counter["output"],
    )
    estimate_cost(model, token_counter)

    return all_scored, all_failed


PRICING = {
    # (input $/MTok, output $/MTok)
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-6": (5.00, 25.00),
}


def estimate_cost(model: str, token_counter: dict):
    key = next((k for k in PRICING if k in model), None)
    if not key:
        return
    in_rate, out_rate = PRICING[key]
    cost = (token_counter["input"] / 1_000_000) * in_rate + \
           (token_counter["output"] / 1_000_000) * out_rate
    log.info("Estimated cost: $%.4f (%s)", cost, model)


def write_outputs(scored: list, failed: list[str], output_dir: Path):
    output_dir.mkdir(exist_ok=True)

    scored_path = output_dir / "scored_claude.csv"
    append = scored_path.exists()
    with open(scored_path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(["word", "valence", "arousal", "dominance"])
        for row in scored:
            writer.writerow(row)
    log.info("Scored words %s to %s", "appended" if append else "written", scored_path)

    failed_path = output_dir / "unscored_claude.txt"
    with open(failed_path, "w", encoding="utf-8") as f:
        for w in failed:
            f.write(w + "\n")
    log.info("Unscored words written to %s", failed_path)


def print_summary(total: int, scored: list, failed: list[str]):
    pct_scored = len(scored) / total * 100 if total else 0
    pct_failed = len(failed) / total * 100 if total else 0

    print()
    print("=" * 50)
    print(f"  Total words sent   : {total:>10,}")
    print(f"  Scored (Claude)    : {len(scored):>10,}  ({pct_scored:.1f}%)")
    print(f"  Still unscored     : {len(failed):>10,}  ({pct_failed:.1f}%)")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Score words via Claude API (VAD)")
    parser.add_argument(
        "--input", "-i",
        default=str(OUTPUT_DIR / "unscored_words.txt"),
        help="Input file with one word per line (default: output/unscored_words.txt)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Claude model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--concurrency", "-j",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Max parallel requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Words per API request (default: {DEFAULT_BATCH_SIZE})",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    words = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # deduplicate preserving order
    seen = set()
    words = [w for w in words if not (w in seen or seen.add(w))]
    log.info("Loaded %d unique words from %s", len(words), input_path)

    scored, failed = asyncio.run(run(
        words=words,
        model=args.model,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
    ))

    write_outputs(scored, failed, Path(args.output_dir))
    print_summary(len(words), scored, failed)


if __name__ == "__main__":
    main()
