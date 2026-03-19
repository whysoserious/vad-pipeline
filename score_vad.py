#!/usr/bin/env python3
"""
score_vad.py — Score corpus words using NRC VAD Lexicon + Stanza lemmatization.

Lexicon format (v2.1, no header, tab-separated, values ~-1..1):
    word/phrase<TAB>valence<TAB>arousal<TAB>dominance

Supports multi-word expressions (bigrams, trigrams) from the lexicon.

Usage:
    python score_vad.py corpus1.txt corpus2.txt ... --lexicon NRC-VAD-Lexicon-v2.1.txt
    python score_vad.py /path/to/dataset/*_lyrics.txt -l data/NRC-VAD-Lexicon-v2.1.txt
"""

import argparse
import csv
import logging
import string
import sys
import zipfile
from collections import Counter
from pathlib import Path

try:
    import nltk
    import requests
    import stanza
    from tqdm import tqdm
except ImportError:
    print("Missing dependencies. Run: pip install requests stanza tqdm nltk")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
LEXICON_PATH = DATA_DIR / "NRC-VAD-Lexicon.txt"
LEXICON_ZIP_URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip"

LEMMA_BATCH = 4096
MAX_NGRAM = 3  # check up to trigrams

# Remove all punctuation EXCEPT apostrophe (needed for contractions: don't, i've)
PUNCT_TABLE = str.maketrans("", "", string.punctuation.replace("'", ""))

# Regex to split on "instrumental" tag that gets concatenated into words in lyrics files
import re
INSTRUMENTAL_RE = re.compile(r"instrumental", re.IGNORECASE)


# ── Lexicon ──────────────────────────────────────────────────────────────────

def download_lexicon():
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "NRC-VAD-Lexicon.zip"
    log.info("Downloading NRC VAD Lexicon from %s", LEXICON_ZIP_URL)
    headers = {"User-Agent": "Mozilla/5.0 (research use)"}
    response = requests.get(LEXICON_ZIP_URL, stream=True, timeout=60, headers=headers)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(desc="Downloading lexicon", total=total, unit="B", unit_scale=True) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))
    log.info("Extracting lexicon...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for name in names:
            if "Lexicon" in name and name.endswith(".txt") and "__MACOSX" not in name:
                with zf.open(name) as src, open(LEXICON_PATH, "wb") as dst:
                    dst.write(src.read())
                log.info("Extracted to %s", LEXICON_PATH)
                break
        else:
            raise RuntimeError(f"Could not find lexicon .txt in zip. Contents: {names}")
    zip_path.unlink()


def load_lexicon(path: Path | None = None) -> dict[str, tuple[float, float, float]]:
    if path is not None:
        lexicon_file = path
        if not lexicon_file.exists():
            log.error("Lexicon file not found: %s", lexicon_file)
            sys.exit(1)
        log.info("Using lexicon file: %s", lexicon_file)
    else:
        lexicon_file = LEXICON_PATH
        if not lexicon_file.exists():
            download_lexicon()

    lexicon: dict[str, tuple[float, float, float]] = {}
    skipped = 0
    with open(lexicon_file, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            # collapse multiple tabs (some files have extra whitespace columns)
            parts = [p for p in parts if p.strip()]
            if len(parts) < 4:
                skipped += 1
                continue
            word = parts[0].strip().lower()
            try:
                lexicon[word] = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                skipped += 1

    unigrams = sum(1 for k in lexicon if " " not in k)
    multigrams = len(lexicon) - unigrams
    if skipped:
        log.warning("Skipped %d malformed lexicon lines", skipped)
    log.info(
        "Loaded lexicon: %d entries (%d unigrams, %d multi-word expressions)",
        len(lexicon), unigrams, multigrams,
    )
    return lexicon


# ── Compound splitting ────────────────────────────────────────────────────────

def build_wordset(lexicon: dict) -> frozenset[str]:
    """English wordset = NLTK words corpus + lexicon unigrams, lowercase."""
    nltk.download("words", quiet=True)
    from nltk.corpus import words as nltk_words
    ws = set(w.lower() for w in nltk_words.words())
    ws.update(k for k in lexicon if " " not in k)
    log.info("English wordset: %d entries (nltk + lexicon)", len(ws))
    return frozenset(ws)


def split_compound(word: str, wordset: frozenset, min_part: int = 3) -> list[str] | None:
    """
    Try to split word into 2 parts where both are known English words.
    Returns list of parts, or None if no valid split found.
    Only tries 2-way splits to keep it simple and fast.
    """
    for i in range(min_part, len(word) - min_part + 1):
        left, right = word[:i], word[i:]
        if left in wordset and right in wordset:
            return [left, right]
    return None


# ── Corpus ───────────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    # Split on "instrumental" tags that get concatenated in scraped lyrics
    text = INSTRUMENTAL_RE.sub(" ", text)
    text = text.lower().translate(PUNCT_TABLE)
    # Strip standalone apostrophes left after translation
    tokens = []
    for w in text.split():
        w = w.strip("'")
        if w and not w.isdigit() and not all(c == "'" for c in w):
            tokens.append(w)
    return tokens


def load_corpus(paths: list[Path], max_ngram: int, wordset: frozenset) -> tuple[Counter, Counter]:
    """Returns (unigram_counts, ngram_counts) for ngrams of size 2..max_ngram."""
    log.info("Loading %d corpus file(s)...", len(paths))
    unigrams: Counter = Counter()
    ngrams: Counter = Counter()
    total_raw = 0
    compounds_split = 0

    for path in tqdm(paths, desc="Reading files", unit="file"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            log.warning("Could not read %s: %s", path, e)
            continue
        tokens = tokenize(text)
        # Expand compound tokens: replace long unknowns with their parts when splittable
        expanded: list[str] = []
        for tok in tokens:
            if len(tok) > 12 and tok.isalpha() and tok not in wordset:
                parts = split_compound(tok, wordset)
                if parts:
                    expanded.extend(parts)
                    compounds_split += 1
                    continue
            expanded.append(tok)
        total_raw += len(expanded)
        unigrams.update(expanded)
        for n in range(2, max_ngram + 1):
            for i in range(len(expanded) - n + 1):
                ngrams[" ".join(expanded[i : i + n])] += 1

    log.info(
        "Corpus stats: %d raw tokens, %d unique unigrams, %d unique n-grams (2..%d), "
        "%d compound tokens split — across %d file(s)",
        total_raw, len(unigrams), len(ngrams), max_ngram, compounds_split, len(paths),
    )
    return unigrams, ngrams


# ── Lemmatization ─────────────────────────────────────────────────────────────

def build_lemma_map(words: list[str]) -> dict[str, str]:
    log.info("Loading Stanza English model (downloads on first run)...")
    stanza.logger.setLevel(logging.WARNING)
    nlp = stanza.Pipeline(
        lang="en",
        processors="tokenize,pos,lemma",
        tokenize_pretokenized=True,
        verbose=False,
        use_gpu=False,
    )

    log.info("Lemmatizing %d unique unigrams with Stanza...", len(words))
    lemma_map: dict[str, str] = {}
    batches = [words[i : i + LEMMA_BATCH] for i in range(0, len(words), LEMMA_BATCH)]
    for batch in tqdm(batches, desc="Lemmatizing", unit="batch"):
        doc = nlp([[w] for w in batch])
        for word, sent in zip(batch, doc.sentences):
            lemma = sent.words[0].lemma or word
            lemma_map[word] = lemma.lower()

    return lemma_map


# ── Scoring ───────────────────────────────────────────────────────────────────

def score(
    unigrams: Counter,
    ngrams: Counter,
    lexicon: dict,
    lemma_map: dict[str, str],
) -> tuple[list, list]:
    # --- unigrams: map each surface form → canonical (lemma) ---
    # acc[canonical] = [v, a, d, total_freq, match_type]
    acc: dict[str, list] = {}

    for word, freq in tqdm(unigrams.items(), desc="Scoring unigrams", unit="word"):
        lemma = lemma_map.get(word, word)

        if word in lexicon:
            key, match = word, "exact"
        elif lemma in lexicon:
            key, match = lemma, "lemma"
        else:
            key = lemma  # canonical even for unscored
            if key not in acc:
                acc[key] = [None, None, None, 0, "unscored"]
            acc[key][3] += freq
            continue

        v, a, d = lexicon[key]
        if key not in acc:
            acc[key] = [v, a, d, 0, match]
        acc[key][3] += freq

    scored: list = []
    unscored: list = []
    for canonical, (v, a, d, freq, match) in acc.items():
        if match == "unscored":
            unscored.append((canonical, freq))
        else:
            scored.append((canonical, v, a, d, freq, match))

    # --- multi-word expressions (no dedup needed) ---
    mwe_scored = 0
    for phrase, freq in tqdm(ngrams.items(), desc="Scoring n-grams", unit="phrase"):
        if phrase in lexicon:
            v, a, d = lexicon[phrase]
            scored.append((phrase, v, a, d, freq, "mwe"))
            mwe_scored += 1
    if mwe_scored:
        log.info("Scored %d multi-word expressions", mwe_scored)

    return scored, unscored


# ── Output ────────────────────────────────────────────────────────────────────

def write_outputs(scored: list, unscored: list):
    OUTPUT_DIR.mkdir(exist_ok=True)

    # scored: (canonical, v, a, d, freq, match_type) — sorted by freq desc
    scored_path = OUTPUT_DIR / "scored_words.csv"
    with open(scored_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "valence", "arousal", "dominance", "frequency", "match_type"])
        for row in sorted(scored, key=lambda x: -x[4]):
            writer.writerow(row)
    log.info("Scored entries written to %s", scored_path)

    unscored_path = OUTPUT_DIR / "unscored_words.txt"
    with open(unscored_path, "w", encoding="utf-8") as f:
        for word, _freq in sorted(unscored, key=lambda x: -x[1]):
            f.write(word + "\n")
    log.info("Unscored words written to %s", unscored_path)


def print_summary(scored: list, unscored: list):
    total_unigrams = sum(1 for r in scored if r[5] != "mwe") + len(unscored)
    exact = sum(1 for r in scored if r[5] == "exact")
    via_lemma = sum(1 for r in scored if r[5] == "lemma")
    mwe = sum(1 for r in scored if r[5] == "mwe")
    scored_uni = exact + via_lemma
    pct = lambda n, d: n / d * 100 if d else 0

    print()
    print("=" * 60)
    print(f"  Unique unigrams total  : {total_unigrams:>10,}")
    print(f"  Scored unigrams        : {scored_uni:>10,}  ({pct(scored_uni, total_unigrams):.1f}%)")
    print(f"    — exact match        : {exact:>10,}")
    print(f"    — via lemma          : {via_lemma:>10,}")
    print(f"  Unscored unigrams      : {len(unscored):>10,}  ({pct(len(unscored), total_unigrams):.1f}%)")
    print(f"  Multi-word expressions : {mwe:>10,}")
    print("=" * 60)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Score corpus words with NRC VAD Lexicon + Stanza lemmatization"
    )
    parser.add_argument("files", nargs="+", help="Corpus text files")
    parser.add_argument(
        "--lexicon", "-l", required=True,
        help="Path to NRC-VAD-Lexicon.txt",
    )
    parser.add_argument(
        "--no-lemma", action="store_true",
        help="Skip lemmatization (faster, lower coverage)",
    )
    parser.add_argument(
        "--max-ngram", type=int, default=MAX_NGRAM,
        help=f"Max n-gram size for multi-word matching (default: {MAX_NGRAM})",
    )
    args = parser.parse_args()

    paths = [Path(p) for p in args.files]
    missing = [p for p in paths if not p.exists()]
    if missing:
        log.error("Files not found: %s", missing)
        sys.exit(1)

    lexicon = load_lexicon(Path(args.lexicon))
    wordset = build_wordset(lexicon)
    unigrams, ngrams = load_corpus(paths, args.max_ngram, wordset)

    # Only keep ngrams that appear in lexicon (save memory)
    lexicon_mwe = {k for k in lexicon if " " in k}
    ngrams = Counter({k: v for k, v in ngrams.items() if k in lexicon_mwe})
    log.info("N-grams matching lexicon MWE entries: %d", len(ngrams))

    if args.no_lemma:
        lemma_map: dict = {}
    else:
        lemma_map = build_lemma_map(list(unigrams.keys()))

    scored, unscored = score(unigrams, ngrams, lexicon, lemma_map)
    write_outputs(scored, unscored)
    print_summary(scored, unscored)


if __name__ == "__main__":
    main()
