"""Step 6 (optional, slow): repeat the comparison with several seeds.

Scores only the match with subreddits, for every size and group count, so
that a gap between two methods can be told apart from luck.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from models import (DIMS, GROUP_COUNTS, as_frame, bin_vectors, bin_words,
                    doc2vec_vectors, group_posts, neighbour_match,
                    random_bins, subreddit_agreement, tfidf_vectors,
                    word_vectors)
from store import load_posts, options


def one_seed(job):
    """Score all four methods for one seed."""
    docs, subreddits, seed = job
    vocab, vectors = word_vectors(docs, seed)
    lengths = np.log1p([[len(d)] for d in docs])
    rows = []

    def add(name, dim, made, scale=True):
        match = neighbour_match(made, subreddits) if scale else np.nan
        for k in GROUP_COUNTS:
            found = group_posts(made, k, seed) if scale else \
                np.digitize(made[:, 0], np.quantile(
                    made[:, 0], np.arange(1, k) / k))
            rows.append({'method': name, 'dim': dim, 'n_clusters': k,
                         'seed': seed, 'neighbour_match': match,
                         **subreddit_agreement(found, subreddits)})

    for dim in DIMS:
        add('Doc2Vec', dim, doc2vec_vectors(docs, dim, seed))
        add('Word2Vec_bins', dim, bin_vectors(
            docs, bin_words(vocab, vectors, dim, seed), dim))
        add('TFIDF_SVD', dim, tfidf_vectors(docs, dim, seed))
        add('Random_bins', dim, bin_vectors(
            docs, random_bins(vocab, dim, seed), dim))
    add('Length_only', 1, lengths, scale=False)
    return rows


def main():
    args = options(__doc__, seeds={'type': int, 'default': 5},
                   jobs={'type': int, 'default': 4},
                   out={'type': Path, 'default': None})
    posts = load_posts(args.folder)
    docs, names = posts['words'].tolist(), posts['subreddit'].to_numpy()
    jobs = [(docs, names, seed) for seed in range(1, args.seeds + 1)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for part in pool.map(one_seed, jobs) for row in part]
    table = as_frame(rows)
    table.to_csv(args.out or args.folder / 'seed_check.csv', index=False)
    per_seed = table.groupby(['method', 'seed'])[['ami', 'neighbour_match']]
    print('Averages over all sizes and group counts, then over seeds:')
    print(per_seed.mean().groupby('method').agg(['mean', 'min', 'max'])
          .round(3).to_string())


if __name__ == '__main__':
    main()
