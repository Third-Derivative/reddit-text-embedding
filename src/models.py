"""Turn word lists into vectors, group them, and score the groups."""
from functools import partial
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import Word2Vec, doc2vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_mutual_info_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             homogeneity_score, pairwise_distances,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

DIMS = (50, 100, 300)
GROUP_COUNTS = (4, 5, 8, 10, 15)
SEED = 42

# To infer a vector, gensim starts from random numbers seeded with Python's
# hash(), which differs in every new process. A fixed hash makes runs repeat.
doc2vec.pseudorandom_weak_vector = partial(
    doc2vec.pseudorandom_weak_vector,
    hashfxn=lambda text: crc32(text.encode('utf-8')))


def doc2vec_vectors(docs, dim, seed=SEED, workers=1):
    """Train Doc2Vec and infer one vector per post.

    With one worker and a fixed seed the result is the same on every run.
    With several workers it is not.
    """
    tagged = [TaggedDocument(doc, [str(i)]) for i, doc in enumerate(docs)]
    model = Doc2Vec(vector_size=dim, window=5, min_count=2, workers=workers,
                    epochs=20, seed=seed)
    model.build_vocab(tagged)
    model.train(tagged, total_examples=model.corpus_count, epochs=model.epochs)
    return np.array([model.infer_vector(doc, epochs=20) for doc in docs])


def word_vectors(docs, seed=SEED, workers=1):
    """Train Word2Vec and return (words, vectors)."""
    model = Word2Vec(docs, vector_size=100, window=5, min_count=2,
                     workers=workers, epochs=10, seed=seed)
    return list(model.wv.index_to_key), model.wv.vectors


def bin_words(vocab, vectors, n_bins, seed=SEED):
    """Group similar words into bins with k-means; return {word: bin}."""
    n_bins = min(n_bins, len(vocab))
    labels = KMeans(n_bins, random_state=seed, n_init=10).fit_predict(vectors)
    return {word: int(b) for word, b in zip(vocab, labels)}


def random_bins(vocab, n_bins, seed=SEED):
    """Put words into bins at random, to check that real bins matter."""
    picks = np.random.default_rng(seed).integers(0, n_bins, len(vocab))
    return {word: int(b) for word, b in zip(vocab, picks)}


def bin_vectors(docs, word_to_bin, n_bins):
    """Share of each post's words that falls into each bin."""
    out = np.zeros((len(docs), n_bins))
    for i, doc in enumerate(docs):
        for word in doc:
            if word in word_to_bin:
                out[i, word_to_bin[word]] += 1
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1)


def tfidf_vectors(docs, dim, seed=SEED):
    """Plain word counts (TF-IDF) shortened with SVD: the simple baseline."""
    tfidf = TfidfVectorizer(analyzer=list, min_df=2, sublinear_tf=True)
    counts = tfidf.fit_transform(docs)
    dim = min(dim, min(counts.shape) - 1)
    return TruncatedSVD(dim, random_state=seed).fit_transform(counts)


def group_posts(vectors, k, seed=SEED):
    """K-means on vectors scaled to length one."""
    return KMeans(k, random_state=seed, n_init=10).fit_predict(
        normalize(vectors))


def cosine_distances(vectors):
    """Distance between every two posts, worked out once per method."""
    apart = pairwise_distances(normalize(vectors), metric='cosine')
    np.fill_diagonal(apart, 0)
    return apart


def internal_scores(vectors, labels, apart=None):
    """How tight the groups are, measured in the method's own space.

    K-means on unit vectors and cosine silhouette agree, because the squared
    Euclidean distance between unit vectors is 2 * (1 - cosine). The scores
    can't be compared across methods, whose spaces differ. ``apart`` takes the
    distances from ``cosine_distances``, to reuse them between groupings.
    """
    unit = normalize(vectors)
    if apart is None:
        apart = cosine_distances(vectors)
    return {
        'silhouette': silhouette_score(apart, labels, metric='precomputed'),
        'davies_bouldin': davies_bouldin_score(unit, labels),
        'calinski_harabasz': calinski_harabasz_score(unit, labels),
    }


def subreddit_agreement(labels, subreddits):
    """How well the groups match the subreddits, ignoring unknown ones."""
    known = np.asarray(subreddits) != ''
    truth, found = np.asarray(subreddits)[known], np.asarray(labels)[known]
    return {
        'ami': adjusted_mutual_info_score(truth, found),
        'homogeneity': homogeneity_score(truth, found),
    }


def neighbour_match(vectors, subreddits):
    """Share of posts whose closest other post is from the same subreddit."""
    known = np.asarray(subreddits) != ''
    names = np.asarray(subreddits)[known]
    unit = normalize(np.asarray(vectors)[known])
    finder = NearestNeighbors(n_neighbors=2, metric='cosine').fit(unit)
    near = finder.kneighbors(unit, return_distance=False)
    own = np.arange(len(unit))
    other = np.where(near[:, 0] == own, near[:, 1], near[:, 0])
    return float((names[other] == names).mean())


def score_grid(name, dim, vectors, subreddits, group_counts=GROUP_COUNTS):
    """Score one set of vectors for every group count; return rows, labels."""
    rows, labels = [], {}
    match = neighbour_match(vectors, subreddits)
    apart = cosine_distances(vectors)
    for k in group_counts:
        found = group_posts(vectors, k)
        labels[k] = found
        rows.append({
            'method': name, 'dim': dim, 'n_clusters': k,
            **internal_scores(vectors, found, apart),
            **subreddit_agreement(found, subreddits),
            'neighbour_match': match,
            'largest_group': np.bincount(found).max() / len(found),
        })
    return rows, labels


def best_rows(scores, by='silhouette'):
    """The best row per method for one score."""
    picks = scores.dropna(subset=[by]).groupby('method')[by].idxmax()
    return scores.loc[picks].reset_index(drop=True)


def random_label_rows(n_posts, subreddits, seed=SEED,
                      group_counts=GROUP_COUNTS):
    """Agreement with subreddits when posts are grouped by dice."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in group_counts:
        found = rng.integers(0, k, n_posts)
        rows.append({'method': 'Random_labels', 'dim': 0, 'n_clusters': k,
                     **subreddit_agreement(found, subreddits),
                     'largest_group': np.bincount(found).max() / n_posts})
    return rows


def as_frame(rows):
    """Scores as a table rounded for saving."""
    return pd.DataFrame(rows).round(6)
