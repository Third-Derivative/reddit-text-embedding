"""Step 2: one Doc2Vec vector per post, in three sizes."""
import numpy as np

from models import DIMS, SEED, doc2vec_vectors
from store import load_posts, options


def main():
    args = options(__doc__, seed={'type': int, 'default': SEED},
                   workers={'type': int, 'default': 1,
                            'help': 'more than 1 is faster, not repeatable'})
    docs = load_posts(args.folder)['words'].tolist()
    for dim in DIMS:
        vectors = doc2vec_vectors(docs, dim, args.seed, args.workers)
        np.save(args.folder / f'doc2vec_{dim}.npy', vectors)
        print(f'Saved Doc2Vec vectors, size {dim}')


if __name__ == '__main__':
    main()
