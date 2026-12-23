"""Step 3: group words into bins with Word2Vec, then count bins per post.

Also saves the two baselines: words put into bins at random, and plain
TF-IDF shortened with SVD.
"""
import numpy as np
import pandas as pd

from models import (DIMS, SEED, bin_vectors, bin_words, random_bins,
                    tfidf_vectors, word_vectors)
from store import load_posts, options


def main():
    args = options(__doc__, seed={'type': int, 'default': SEED})
    docs = load_posts(args.folder)['words'].tolist()
    vocab, vectors = word_vectors(docs, args.seed)
    bins = pd.DataFrame({'word': vocab})
    for dim in DIMS:
        learned = bin_words(vocab, vectors, dim, args.seed)
        bins[f'bin_{dim}'] = bins['word'].map(learned)
        dice = random_bins(vocab, dim, args.seed)
        for name, table in (('wordbins', learned), ('randombins', dice)):
            np.save(args.folder / f'{name}_{dim}.npy',
                    bin_vectors(docs, table, dim))
        np.save(args.folder / f'tfidf_{dim}.npy',
                tfidf_vectors(docs, dim, args.seed))
        print(f'Saved bins and baselines, size {dim}')
    bins.to_csv(args.folder / 'word_bins.csv', index=False)


if __name__ == '__main__':
    main()
