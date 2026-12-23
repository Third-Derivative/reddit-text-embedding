"""Step 2: one Doc2Vec vector per post, in three sizes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

from models import DIMS, SEED, doc2vec_vectors
from store import load_posts, options


def main():
    args = options(__doc__, seed={'type': int, 'default': SEED},
                   workers={'type': int, 'default': 1,
                            'help': 'more than 1 is faster, not repeatable'})
    docs = load_posts(args.folder)['words'].tolist()
    # Each size is a separate model, so they can be trained side by side and
    # still come out the same.
    with ProcessPoolExecutor(len(DIMS)) as pool:
        made = pool.map(doc2vec_vectors, repeat(docs), DIMS,
                        repeat(args.seed), repeat(args.workers))
        for dim, vectors in zip(DIMS, made):
            np.save(args.folder / f'doc2vec_{dim}.npy', vectors)
            print(f'Saved Doc2Vec vectors, size {dim}')


if __name__ == '__main__':
    main()
