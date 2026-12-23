"""Step 5: describe the groups of one setting by size, subreddit and words."""
import math
from collections import Counter

import pandas as pd

from store import load_posts, options


def telling_words(posts, labels, top=10):
    """Words that are most over-represented in each group.

    Counts posts, not mentions, and compares the share of posts with a word
    inside a group to the share outside it.
    """
    inside, sizes = {}, Counter(labels)
    everywhere = Counter()
    for doc, label in zip(posts['words'], labels):
        seen = set(doc)
        inside.setdefault(label, Counter()).update(seen)
        everywhere.update(seen)
    total, out = len(posts), {}
    for label, counts in inside.items():
        rest = max(total - sizes[label], 1)

        def score(word):
            here = counts[word]
            there = everywhere[word] - here
            lift = ((here + 0.5) / (sizes[label] + 1)) / (
                (there + 0.5) / (rest + 1))
            return here * math.log(lift)
        out[label] = sorted(counts, key=lambda w: (-score(w), w))[:top]
    return out


def main():
    args = options(__doc__, method={'default': 'doc2vec', 'choices': (
        'doc2vec', 'wordbins', 'tfidf', 'randombins')},
        dim={'type': int, 'default': 300}, k={'type': int, 'default': 10})
    posts = load_posts(args.folder)
    path = args.folder / 'labels.csv'
    if not path.exists():
        raise SystemExit(f'{path} is missing. Run 4_cluster_eval.py first.')
    table = pd.read_csv(path)
    column = f'{args.method}_{args.dim}_k{args.k}'
    if column not in table:
        raise SystemExit(f'No labels for {column}')
    labels = table[column].tolist()
    found = telling_words(posts, labels)
    for label, size in sorted(Counter(labels).items()):
        names = Counter(s or '(unknown)' for s, g in
                        zip(posts['subreddit'], labels) if g == label)
        shares = ', '.join(f'{name} {count / size:.0%}'
                           for name, count in names.most_common(3))
        print(f'Group {label}: {size} posts\n  from   {shares}\n'
              f'  words  {", ".join(found[label])}')


if __name__ == '__main__':
    main()
