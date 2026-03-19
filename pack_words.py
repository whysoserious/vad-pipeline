#!/usr/bin/env python3
"""
Pack words from a file into a word-search-style character grid.
Words can be placed horizontally (left→right) or vertically (top→down).
Words may share letters at crossing points (crossword-style).
"""

import random
import string
import sys
import argparse
import logging
import time

log = logging.getLogger('pack_words')


def can_place(grid, word, row, col, direction, height, width):
    """Return True if word fits at (row, col) in the given direction without conflicts."""
    if direction == 'H':
        if col + len(word) > width:
            return False
        for i, ch in enumerate(word):
            cell = grid[row][col + i]
            if cell != '.' and cell != ch:
                return False
    else:  # 'V'
        if row + len(word) > height:
            return False
        for i, ch in enumerate(word):
            cell = grid[row + i][col]
            if cell != '.' and cell != ch:
                return False
    return True


def count_intersections(grid, word, row, col, direction):
    """Count how many cells of this placement overlap with already-placed letters."""
    hits = 0
    if direction == 'H':
        for i, ch in enumerate(word):
            if grid[row][col + i] == ch:
                hits += 1
    else:
        for i, ch in enumerate(word):
            if grid[row + i][col] == ch:
                hits += 1
    return hits


def place(grid, word, row, col, direction):
    if direction == 'H':
        for i, ch in enumerate(word):
            grid[row][col + i] = ch
    else:
        for i, ch in enumerate(word):
            grid[row + i][col] = ch


def try_pack(words, width, height, attempt_num):
    """One packing attempt; returns (grid, list_of_placed_words)."""
    log.debug('  Attempt %d: shuffling %d words', attempt_num, len(words))
    grid = [['.' for _ in range(width)] for _ in range(height)]
    placed = []
    failed = []

    # Shuffle within length groups — shortest first to maximise word count,
    # randomised within each group for variety across attempts.
    shuffled = words[:]
    random.shuffle(shuffled)
    shuffled.sort(key=len)

    for word in shuffled:
        valid = []
        for direction in ('H', 'V'):
            for r in range(height):
                for c in range(width):
                    if can_place(grid, word, r, c, direction, height, width):
                        score = count_intersections(grid, word, r, c, direction)
                        valid.append((score, r, c, direction))

        if not valid:
            log.debug('    ✗ "%s" — no valid position found', word)
            failed.append(word)
            continue

        # Prefer intersections first, then among equal-intersection placements
        # prefer those that leave more space (closer to edges / already-dense areas).
        max_score = max(s for s, *_ in valid)
        best = [v for v in valid if v[0] == max_score]
        _, r, c, direction = random.choice(best)
        place(grid, word, r, c, direction)
        placed.append(word)
        log.debug(
            '    ✓ "%s" → %s at row=%d col=%d  (intersections=%d, candidates=%d)',
            word, direction, r, c, max_score, len(valid),
        )

    log.debug(
        '  Attempt %d result: %d/%d placed, %d failed: %s',
        attempt_num, len(placed), len(words), len(failed),
        ', '.join(failed) if failed else '—',
    )
    return grid, placed


def progress_bar(current, total, best, target, bar_width=40):
    filled = int(bar_width * current / total)
    bar = '█' * filled + '░' * (bar_width - filled)
    pct = 100 * current / total
    print(f'\r[{bar}] {pct:5.1f}%  attempt {current}/{total}  best: {best}/{target} words',
          end='', flush=True)


def pack_words(words, width, height, attempts=30):
    """Run multiple attempts and return the best result."""
    log.info('Starting %d packing attempts for %d words into %dx%d grid',
             attempts, len(words), width, height)
    t_start = time.perf_counter()

    best_grid, best_placed = None, []
    new_best_at = []

    for i in range(1, attempts + 1):
        t_attempt = time.perf_counter()
        grid, placed = try_pack(words, width, height, i)
        elapsed = time.perf_counter() - t_attempt

        if len(placed) > len(best_placed):
            best_placed = placed
            best_grid = grid
            new_best_at.append(i)
            log.info('  New best at attempt %d: %d/%d words  (%.3fs)',
                     i, len(best_placed), len(words), elapsed)
        else:
            log.debug('  Attempt %d: no improvement (%.3fs)', i, elapsed)

        progress_bar(i, attempts, len(best_placed), len(words))

        if len(best_placed) == len(words):
            log.info('  All words placed — stopping early at attempt %d', i)
            break

    print()  # newline after progress bar

    total_elapsed = time.perf_counter() - t_start
    log.info('Finished in %.2fs; best found at attempts: %s', total_elapsed, new_best_at)

    missing = [w for w in words if w not in best_placed]
    if missing:
        log.info('Words that did not fit in best attempt: %s', ', '.join(missing))

    # Fill empty cells with random lowercase letters
    filled_cells = 0
    for r in range(height):
        for c in range(width):
            if best_grid[r][c] == '.':
                best_grid[r][c] = random.choice(string.ascii_lowercase)
                filled_cells += 1

    total_cells = width * height
    word_cells = total_cells - filled_cells
    log.info('Grid fill: %d/%d cells used by words (%.1f%%)',
             word_cells, total_cells, 100 * word_cells / total_cells)

    return best_grid, best_placed


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Pack words from a file into a character grid (word-search / crossword style).\n'
            'Words are placed horizontally (left→right) or vertically (top→down).\n'
            'They may share letters at crossing points but never conflict.\n'
            'Empty cells are filled with random lowercase letters.\n\n'
            'Example:\n'
            '  %(prog)s --wordfile words.txt --width 20 --height 15\n'
            '  %(prog)s --wordfile words.txt --width 30 --height 20 --attempts 50 --output grid.txt'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--wordfile', '-w',
        required=True,
        metavar='FILE',
        help=(
            'Path to a plain-text file containing the words to pack, '
            'one word per line. Lines are stripped and lowercased; '
            'blank lines and words longer than max(WIDTH, HEIGHT) are ignored.'
        ),
    )
    parser.add_argument(
        '--width', '-x',
        required=True,
        type=int,
        metavar='N',
        help='Number of columns in the grid (x dimension).',
    )
    parser.add_argument(
        '--height', '-y',
        required=True,
        type=int,
        metavar='N',
        help='Number of rows in the grid (y dimension).',
    )
    parser.add_argument(
        '--attempts', '-a',
        type=int,
        default=30,
        metavar='N',
        help=(
            'How many independent random packing attempts to run. '
            'The attempt that places the most words is kept. '
            'Higher values give better results at the cost of speed. '
            '(default: 30)'
        ),
    )
    parser.add_argument(
        '--output', '-o',
        metavar='FILE',
        default=None,
        help=(
            'Write only the raw character grid to this file. '
            'The summary (words packed, word list) and progress bar are always printed to the terminal.'
        ),
    )
    parser.add_argument(
        '--log-level', '-l',
        default='INFO',
        metavar='LEVEL',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help=(
            'Logging verbosity. '
            'WARNING: only errors and warnings. '
            'INFO: per-attempt summary, timing, fill stats (default). '
            'DEBUG: every word placement decision and candidate count.'
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s  %(levelname)-7s  %(message)s',
        datefmt='%H:%M:%S',
        stream=sys.stderr,
    )

    log.info('Reading words from %s', args.wordfile)
    with open(args.wordfile, 'r', encoding='utf-8') as f:
        raw = [line.strip().lower() for line in f if line.strip()]
    log.info('Read %d raw words', len(raw))

    max_dim = max(args.width, args.height)
    skipped = [w for w in raw if len(w) > max_dim]
    words   = [w for w in raw if len(w) <= max_dim]

    if skipped:
        log.warning('Skipping %d words that exceed grid dimensions: %s',
                    len(skipped), ', '.join(skipped))

    random.shuffle(words)
    log.info('Words to place: %d  (longest: %d chars, shortest: %d chars)',
             len(words), max(len(w) for w in words) if words else 0, min(len(w) for w in words) if words else 0)

    grid, placed = pack_words(words, args.width, args.height, args.attempts)

    # Grid rows only — go to output file (or stdout if no --output)
    grid_lines = []
    for row in grid:
        grid_lines.append(' '.join(row))
    grid_text = '\n'.join(grid_lines)

    # Summary — always goes to the terminal
    total_cells = args.width * args.height
    avg_len = sum(len(w) for w in words) / len(words) if words else 0
    theoretical_max = int(total_cells / avg_len) if avg_len else 0
    summary_lines = [
        f"Packed {len(placed)}/{len(raw)} words "
        f"({len(placed)}/{len(words)} that fit in the grid).",
        f"Grid capacity: {total_cells} cells, avg word length: {avg_len:.1f} chars, "
        f"theoretical max ~{theoretical_max} words (without intersections).",
    ]
    if placed:
        summary_lines.append("Placed: " + ', '.join(placed))
    if skipped:
        summary_lines.append("Too long to fit: " + ', '.join(skipped))

    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(grid_text + '\n')
        log.info('Grid written to %s', args.output)
        print('\n'.join(summary_lines))
    else:
        print(grid_text)
        print()
        print('\n'.join(summary_lines))


if __name__ == '__main__':
    main()
