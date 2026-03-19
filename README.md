# metal-keywords — Sentiment Analysis Toolkit for Text Corpora

A pipeline for analysing the emotional sentiment of large text corpora using the **NRC Valence–Arousal–Dominance (VAD) Lexicon**. Words are scored on three psycholinguistic dimensions, ranked by negative sentiment intensity, and optionally visualised as a word-search grid.

Originally built for lyrics corpora; works with any plain-text input.

---

## What is Valence–Arousal–Dominance (VAD)?

The **VAD model** is a standard framework in affective psychology for describing the emotional content of a word on three independent dimensions:

| Dimension | Low end | High end | Example contrast |
|-----------|---------|----------|-----------------|
| **Valence** | negative, unpleasant | positive, pleasant | *death* (low) vs. *joy* (high) |
| **Arousal** | calm, sleepy | excited, agitated | *serene* (low) vs. *rage* (high) |
| **Dominance** | submissive, controlled | dominant, in control | *afraid* (low) vs. *powerful* (high) |

In the NRC VAD Lexicon v2.1, scores are expressed on a **[−1, 1]** scale (or equivalently [0, 1] depending on the version). This toolkit normalises to the lexicon's native scale.

**Sentiment score** used in this toolkit is a weighted composite of all three:

```
sentiment = −valence × w_v  +  arousal × w_a  −  dominance × w_d
```

Higher score → more negatively intense (e.g. violent, fearful, distressing words).
Weights can be tuned via CLI flags (`--wv`, `--wa`, `--wd`).

---

## Scripts

### 1. `score_vad.py` — VAD scoring via lexicon + lemmatisation

Tokenises corpus files, lemmatises every unique word with **Stanza**, and looks up each word (and its lemma) in the NRC VAD Lexicon. Also matches multi-word expressions (bigrams, trigrams).

**Output:**
- `output/scored_words.csv` — every matched word with its valence, arousal, dominance, frequency, and match type (`exact`, `lemma`, `mwe`)
- `output/unscored_words.txt` — words not found in the lexicon (input for Step 1b)

**Usage:**
```bash
python score_vad.py corpus/*.txt --lexicon lexicon/NRC-VAD-Lexicon-v2.1.txt
python score_vad.py corpus/*.txt -l lexicon/NRC-VAD-Lexicon-v2.1.txt --no-lemma
```

| Flag | Default | Description |
|------|---------|-------------|
| `files` | *(required)* | One or more corpus text files |
| `--lexicon` / `-l` | *(required)* | Path to NRC-VAD-Lexicon.txt |
| `--no-lemma` | off | Skip Stanza lemmatisation (faster, lower coverage) |
| `--max-ngram` | 3 | Max n-gram size for multi-word expression matching |

---

### 1b. `score_claude.py` — VAD scoring via Claude API (fallback)

For words that the lexicon couldn't score, uses the **Claude API** (Anthropic) to estimate VAD values. Claude is prompted as a psycholinguistics expert and returns scores in CSV format.

**Output:**
- `output/scored_claude.csv` — Claude-scored words with valence, arousal, dominance
- `output/unscored_claude.txt` — words Claude also couldn't reliably score

**Usage:**
```bash
python score_claude.py
python score_claude.py --input output/unscored_words.txt --model claude-haiku-4-5-20251001 -j 10
python score_claude.py --model claude-sonnet-4-6 --batch-size 100 -j 3
```

Requires the `ANTHROPIC_API_KEY` environment variable to be set.

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | `output/unscored_words.txt` | Words to score (one per line) |
| `--output-dir` | `output/` | Directory for output files |
| `--model` / `-m` | `claude-haiku-4-5-20251001` | Claude model to use |
| `--concurrency` / `-j` | 5 | Max parallel API requests |
| `--batch-size` | 200 | Words per API request |

---

### 2. `rank_sentiment.py` — Rank by negative sentiment intensity

Reads `scored_words.csv`, computes a composite sentiment score for each word, and outputs the top N ranked by most negatively intense.

**Usage:**
```bash
python rank_sentiment.py
python rank_sentiment.py -i output/scored_words.csv -n 200 --min-freq 5
python rank_sentiment.py --wv 1.0 --wa 0.8 --wd 0.2 --format words -o top_words.txt
```

| Flag | Default | Description |
|------|---------|-------------|
| `--input` / `-i` | `output/scored_words.csv` | Input CSV from `score_vad.py` |
| `--output` / `-o` | stdout | Output file path |
| `--top` / `-n` | 100 | How many top words to output (0 = all) |
| `--min-freq` | 1 | Minimum corpus frequency filter |
| `--wv` | 1.0 | Valence weight in sentiment formula |
| `--wa` | 0.5 | Arousal weight in sentiment formula |
| `--wd` | 0.3 | Dominance weight in sentiment formula |
| `--format` | `table` | Output format: `table`, `csv`, or `words` (one word per line) |
| `--skip-mwe` | off | Exclude multi-word expressions from ranking |

---

### 3. `pack_words.py` — Word-search grid generator

Takes a list of words and packs them into an X×Y character grid, crossword-style. Words may be placed horizontally (left→right) or vertically (top→down) and can share letters at intersections. Empty cells are filled with random lowercase letters.

Useful for visualising the top-ranked sentiment words as a word-search puzzle.

**Usage:**
```bash
python pack_words.py --wordfile top_words.txt --width 40 --height 30
python pack_words.py -w top_words.txt -x 40 -y 30 -a 50 -o output/crossword.txt
```

| Flag | Default | Description |
|------|---------|-------------|
| `--wordfile` / `-w` | *(required)* | Word list file (one word per line) |
| `--width` / `-x` | *(required)* | Grid width in columns |
| `--height` / `-y` | *(required)* | Grid height in rows |
| `--attempts` / `-a` | 30 | Number of random packing attempts; the best is kept |
| `--output` / `-o` | stdout | Write raw grid to this file; summary always goes to terminal |
| `--log-level` / `-l` | `INFO` | Logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

---

## Workflow

```
corpus text files
        │
        ▼
  score_vad.py  ──────────────────────────────────────────────┐
        │                                                      │
        ├── output/scored_words.csv                           │
        └── output/unscored_words.txt                         │
                    │                                          │
                    ▼  (optional — requires Anthropic API key) │
             score_claude.py                                   │
                    │                                          │
                    └── output/scored_claude.csv               │
                                                               │
        ┌──────────────────────────────────────────────────────┘
        ▼
  rank_sentiment.py
        │
        └── top_words.txt  (e.g. top 1000 by sentiment score)
                    │
                    ▼
           pack_words.py
                    │
                    └── output/crossword.txt
```

---

## Installation

**Python 3.10+ required.**

```bash
pip install requests stanza tqdm nltk anthropic
```

On first run, `score_vad.py` will automatically:
1. Download the NRC VAD Lexicon zip from `saifmohammad.com`
2. Download the Stanza English model (≈ 200 MB, cached in `~/stanza_resources/`)
3. Download the NLTK words corpus

To use `score_claude.py` you also need an Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Lexicon

This toolkit uses the **NRC Valence–Arousal–Dominance Lexicon v2.1** by Saif M. Mohammad (National Research Council Canada).

**Lexicon homepage & download:**
https://saifmohammad.com/WebPages/nrc-vad.html

The lexicon contains approximately 20,000 English words and multi-word expressions annotated with valence, arousal, and dominance scores obtained via Best–Worst Scaling crowdsourcing.

---

## Acknowledgements

- **Saif M. Mohammad** (NRC Canada) for the NRC VAD Lexicon and the NRC Emotion Lexicon.
  *Mohammad, S. M. (2018). Obtaining reliable human ratings of valence, arousal, and dominance for 20,000 English words. Proceedings of ACL 2018.*
- **Stanza** (Stanford NLP Group) for neural lemmatisation.
- **NLTK** for the English wordlist used in compound splitting.
- **Anthropic / Claude** for fallback VAD scoring of out-of-vocabulary words.
