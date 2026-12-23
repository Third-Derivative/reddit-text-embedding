"""Where the numbered steps keep their files, and their shared options."""
import argparse
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / 'data' / 'sample_posts.csv'
MODES = ('corrected', 'shipped', 'blank')


def options(description, **extra):
    """Parse the options that every step takes, plus the step's own."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--mode', choices=MODES, default='corrected',
                        help='which version of the text preparation to use')
    parser.add_argument('--work', type=Path, default=ROOT / 'work',
                        help='folder for generated files (not in git)')
    for name, settings in extra.items():
        parser.add_argument('--' + name.replace('_', '-'), **settings)
    args = parser.parse_args()
    args.folder = args.work / args.mode
    args.folder.mkdir(parents=True, exist_ok=True)
    return args


def save_posts(posts, folder):
    """Save word lists as plain CSV: safe to open, unlike a pickle."""
    table = posts.assign(words=[' '.join(w) for w in posts['words']])
    table.to_csv(folder / 'posts.csv', index=False, quoting=csv.QUOTE_ALL)


def load_posts(folder):
    """Read back what ``save_posts`` wrote."""
    path = folder / 'posts.csv'
    if not path.exists():
        raise SystemExit(f'{path} is missing. Run 1_prepare.py first.')
    posts = pd.read_csv(path, dtype=str, keep_default_na=False)
    posts['words'] = posts['words'].str.split()
    return posts
