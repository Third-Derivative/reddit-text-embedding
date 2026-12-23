"""Step 4: group the posts with k-means and score every setting."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models import (DIMS, GROUP_COUNTS, as_frame, best_rows,
                    random_label_rows, score_grid)
from store import load_posts, options

METHODS = {'doc2vec': 'Doc2Vec', 'wordbins': 'Word2Vec_bins',
           'tfidf': 'TFIDF_SVD', 'randombins': 'Random_bins'}


def score_one(job):
    """Score every group count for one method and size."""
    stem, dim, path, subreddits, group_counts = job
    found, groups = score_grid(METHODS[stem], dim, np.load(path), subreddits,
                               group_counts)
    return found, {f'{stem}_{dim}_k{k}': g for k, g in groups.items()}


def main():
    args = options(__doc__, out={
        'type': Path, 'default': None,
        'help': 'where to save the scores (default: the work folder)'})
    posts = load_posts(args.folder)
    subreddits = posts['subreddit'].to_numpy()
    group_counts = [k for k in GROUP_COUNTS if k < len(posts)]
    rows = random_label_rows(len(posts), subreddits,
                             group_counts=group_counts)
    labels, jobs = {}, []
    for stem in METHODS:
        for dim in DIMS:
            path = args.folder / f'{stem}_{dim}.npy'
            if not path.exists():
                print(f'Skipping {path.name}: not made yet')
                continue
            jobs.append((stem, dim, path, subreddits, group_counts))
    # One thread per process: otherwise every process starts one per core and
    # they get in each other's way, which is far slower than no pool at all.
    with ProcessPoolExecutor(initializer=threadpool_limits,
                             initargs=(1,)) as pool:
        for found, groups in pool.map(score_one, jobs):
            rows += found
            labels.update(groups)
    scores = as_frame(rows)
    out = args.out or args.folder / 'scores.csv'
    scores.to_csv(out, index=False)
    pd.DataFrame(labels).to_csv(args.folder / 'labels.csv', index=False)

    columns = ['method', 'dim', 'n_clusters', 'silhouette', 'ami',
               'homogeneity', 'neighbour_match', 'largest_group']
    for score in ('silhouette', 'ami'):
        print(f'\nBest setting per method by {score}:')
        print(best_rows(scores, score)[columns].round(3).to_string(
            index=False))
    print(f'\nSaved {out}')


if __name__ == '__main__':
    main()
