"""Vectors, groups, scores, and one full run on the made-up sample."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models import (best_rows, bin_vectors, doc2vec_vectors, group_posts,
                    internal_scores, neighbour_match, random_label_rows,
                    subreddit_agreement, word_vectors)

ROOT = Path(__file__).parent.parent
DOCS = [['cat', 'dog', 'pet'], ['stock', 'price', 'bank']] * 15
NAMES = np.array(['pets', 'money'] * 15)


def test_bins_are_shares_and_unknown_words_are_skipped():
    vectors = bin_vectors([['a', 'b', 'a', 'x'], ['x']], {'a': 0, 'b': 1}, 2)
    assert vectors.tolist() == [[2 / 3, 1 / 3], [0, 0]]


def test_one_worker_repeats_exactly():
    assert np.array_equal(doc2vec_vectors(DOCS, 10), doc2vec_vectors(DOCS, 10))
    first, second = word_vectors(DOCS), word_vectors(DOCS)
    assert first[0] == second[0] and np.array_equal(first[1], second[1])


def test_doc2vec_repeats_in_a_new_process():
    code = ("from models import doc2vec_vectors; print(doc2vec_vectors("
            "[['cat', 'dog'], ['stock', 'bank']] * 9, 5).tobytes().hex())")
    outputs = {subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True,
        cwd=ROOT / 'src', check=True,
        env={**os.environ, 'PYTHONHASHSEED': seed}).stdout
        for seed in ('1', '2')}
    assert len(outputs) == 1


def test_blank_posts_make_the_silhouette_look_great():
    rng = np.random.default_rng(0)
    real = np.abs(rng.normal(size=(60, 20)))
    blank = np.tile(np.eye(20)[0], (240, 1))
    before = internal_scores(np.vstack([real, blank]),
                             group_posts(np.vstack([real, blank]), 4))
    after = internal_scores(real, group_posts(real, 4))
    assert before['silhouette'] > 0.7 > 0.3 > after['silhouette']


def test_agreement_is_one_for_a_match_and_zero_for_dice():
    match = subreddit_agreement([0, 1] * 15, NAMES)
    assert match['ami'] == pytest.approx(1)
    dice = random_label_rows(3000, np.repeat(['a', 'b', 'c'], 1000))
    assert all(abs(row['ami']) < 0.01 for row in dice)


def test_agreement_ignores_posts_without_a_subreddit():
    names = np.append(NAMES, ['', ''])
    assert subreddit_agreement([0, 1] * 15 + [0, 1], names)['ami'] == \
        pytest.approx(1)


def test_neighbour_match_skips_the_post_itself():
    vectors = np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]])
    assert neighbour_match(vectors, ['a', 'a', 'b', 'b']) == 1
    assert neighbour_match(vectors, ['a', 'b', 'a', 'b']) == 0


def test_best_rows_copes_with_missing_scores():
    scores = pd.DataFrame({'method': ['x', 'x', 'dice'],
                           'silhouette': [0.1, 0.3, np.nan]})
    assert best_rows(scores)['silhouette'].tolist() == [0.3]


def test_steps_run_on_the_sample(tmp_path):
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}
    for step in ('1_prepare', '2_doc2vec', '3_word2vec_binning',
                 '4_cluster_eval', '5_inspect_clusters'):
        extra = ['--k', '4'] if step.startswith('5') else []
        done = subprocess.run(
            [sys.executable, str(ROOT / 'src' / f'{step}.py'),
             '--work', str(tmp_path), *extra],
            capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr
    scores = pd.read_csv(tmp_path / 'corrected' / 'scores.csv')
    assert set(scores['method']) == {'Doc2Vec', 'Word2Vec_bins', 'TFIDF_SVD',
                                     'Random_bins', 'Random_labels'}
    assert 'Group 0' in done.stdout
