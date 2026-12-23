"""Step 1: read the Reddit export and save one word list per post."""
from pathlib import Path

from store import SAMPLE, options, save_posts
from textdata import MIN_WORDS, prepare


def main():
    args = options(__doc__,
                   csv={'type': Path, 'default': SAMPLE,
                        'help': 'MySQL text dump of the posts'},
                   min_words={'type': int, 'default': MIN_WORDS})
    posts = prepare(args.csv, args.mode, args.min_words)
    save_posts(posts, args.folder)
    lengths = posts['words'].map(len)
    print(f'{len(posts)} posts kept, {lengths.sum()} words, '
          f'median {lengths.median():.0f} words per post')
    print(posts['subreddit'].replace('', '(unknown)').value_counts()
          .to_string())


if __name__ == '__main__':
    main()
