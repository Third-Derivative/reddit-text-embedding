"""Step 4: group the posts with k-means and score every setting."""
from pathlib import Path

import numpy as np
import pandas as pd

from models import (DIMS, GROUP_COUNTS, as_frame, best_rows,
                    random_label_rows, score_grid)
from store import load_posts, options

METHODS = {'doc2vec': 'Doc2Vec', 'wordbins': 'Word2Vec_bins',
           'tfidf': 'TFIDF_SVD', 'randombins': 'Random_bins'}


def main():
    args = options(__doc__, out={
        'type': Path, 'default': None,
        'help': 'where to save the scores (default: the work folder)'})
    posts = load_posts(args.folder)
    subreddits = posts['subreddit'].to_numpy()
    group_counts = [k for k in GROUP_COUNTS if k < len(posts)]
    rows = random_label_rows(len(posts), subreddits,
                             group_counts=group_counts)
    labels = {}
    for stem, name in METHODS.items():
        for dim in DIMS:
            path = args.folder / f'{stem}_{dim}.npy'
            if not path.exists():
                print(f'Skipping {path.name}: not made yet')
                continue
            found, groups = score_grid(name, dim, np.load(path), subreddits,
                                       group_counts)
            rows += found
            labels.update({f'{stem}_{dim}_k{k}': g
                           for k, g in groups.items()})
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
