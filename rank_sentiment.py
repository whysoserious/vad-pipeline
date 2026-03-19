#!/usr/bin/env python3
"""
rank_sentiment.py — Rank scored words by negative sentiment intensity.

Composite sentiment score (higher = more negatively intense):
    sentiment = -valence * w_v  +  arousal * w_a  -  dominance * w_d

Default weights: valence=1.0, arousal=0.5, dominance=0.3
    → strongly negative, highly aroused, low-dominance words rank highest.

Usage:
    python rank_sentiment.py
    python rank_sentiment.py -i output/scored_words.csv -n 200 --min-freq 5
    python rank_sentiment.py --wv 1.0 --wa 0.8 --wd 0.2 --format table
"""

import argparse
import csv
import sys
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "output"
DEFAULT_INPUT = OUTPUT_DIR / "scored_words.csv"


def load_scored(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append({
                    "word": r["word"],
                    "valence": float(r["valence"]),
                    "arousal": float(r["arousal"]),
                    "dominance": float(r["dominance"]),
                    "frequency": int(r["frequency"]),
                    "match_type": r["match_type"],
                })
            except (ValueError, KeyError):
                continue
    return rows


def sentiment_score(row: dict, wv: float, wa: float, wd: float) -> float:
    return -row["valence"] * wv + row["arousal"] * wa - row["dominance"] * wd


def main():
    parser = argparse.ArgumentParser(
        description="Rank words by negative sentiment intensity (negative valence × high arousal)"
    )
    parser.add_argument("-i", "--input", default=str(DEFAULT_INPUT), help="scored_words.csv path")
    parser.add_argument("-o", "--output", default=None, help="Output CSV (default: stdout)")
    parser.add_argument("-n", "--top", type=int, default=100, help="Show top N (default: 100, 0=all)")
    parser.add_argument("--min-freq", type=int, default=1, help="Min frequency filter (default: 1)")
    parser.add_argument("--wv", type=float, default=1.0, help="Valence weight (default: 1.0)")
    parser.add_argument("--wa", type=float, default=0.5, help="Arousal weight (default: 0.5)")
    parser.add_argument("--wd", type=float, default=0.3, help="Dominance weight (default: 0.3)")
    parser.add_argument("--format", choices=["csv", "table", "words"], default="table", help="Output format (words = one word per line)")
    parser.add_argument("--skip-mwe", action="store_true", help="Skip multi-word expressions")
    args = parser.parse_args()

    rows = load_scored(Path(args.input))
    if not rows:
        print("No data loaded.", file=sys.stderr)
        sys.exit(1)

    # Filter
    filtered = [r for r in rows if r["frequency"] >= args.min_freq]
    if args.skip_mwe:
        filtered = [r for r in filtered if r["match_type"] != "mwe"]

    # Score & sort
    for r in filtered:
        r["sentiment_score"] = sentiment_score(r, args.wv, args.wa, args.wd)
    filtered.sort(key=lambda r: -r["sentiment_score"])

    if args.top > 0:
        filtered = filtered[: args.top]

    # Output
    if args.format == "words":
        out = open(args.output, "w") if args.output else sys.stdout
        for r in filtered:
            out.write(r["word"] + "\n")
        if args.output:
            out.close()
            print(f"Written {len(filtered)} words to {args.output}", file=sys.stderr)
    elif args.format == "table" and args.output is None:
        print(f"\n{'#':>4}  {'WORD':<25} {'SENT':>6} {'VAL':>6} {'ARO':>6} {'DOM':>6} {'FREQ':>7}")
        print("─" * 75)
        for i, r in enumerate(filtered, 1):
            print(
                f"{i:>4}  {r['word']:<25} {r['sentiment_score']:>6.3f} "
                f"{r['valence']:>6.3f} {r['arousal']:>6.3f} {r['dominance']:>6.3f} "
                f"{r['frequency']:>7,}"
            )
    else:
        out = open(args.output, "w", newline="") if args.output else sys.stdout
        writer = csv.writer(out)
        writer.writerow(["rank", "word", "sentiment_score", "valence", "arousal", "dominance", "frequency", "match_type"])
        for i, r in enumerate(filtered, 1):
            writer.writerow([
                i, r["word"],
                f"{r['sentiment_score']:.4f}", f"{r['valence']:.3f}", f"{r['arousal']:.3f}", f"{r['dominance']:.3f}",
                r["frequency"], r["match_type"],
            ])
        if args.output:
            out.close()
            print(f"Written {len(filtered)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
