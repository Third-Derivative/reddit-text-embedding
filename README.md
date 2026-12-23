# Two ways to turn Reddit posts into numbers

**Retired, December 2026.** A class project (DSCI 560, fall 2025), kept as a
finished example. Nobody maintains it.

It compares Doc2Vec, which learns one vector per post, with "Word2Vec bins",
which sorts similar words into bins and counts how often each post uses each
bin. Both are used to group posts with k-means.

## First result and corrected result

| | Blank rows kept | As published, October 2025 | Corrected |
| --- | ---: | ---: | ---: |
| Rows used | 10,584 | 2,190 | 4,633 |
| Rows without any text | 8,394 | 0 | 0 |
| Best silhouette, Doc2Vec | 0.397 | 0.207 | 0.075 |
| Best silhouette, Word2Vec bins | 0.826 | 0.133 | 0.125 |

The silhouette score runs from -1 to 1 and says how tight the groups are. It
does not say whether they mean anything.

- **Blank rows looked like a great result.** Missing text was turned into the
  words "none" and "nan". Four rows in five were such blanks: 2,351 posts
  without text, and 6,043 leftovers of posts that the loader had broken into
  pieces. They are all alike, so they formed perfect groups. This was fixed
  before publishing. The first column is a rerun.
- **The published version still read the file wrongly.** The export is a MySQL
  dump with ten fields per row. The loader kept only the last field, so it
  lost the title of all 5,000 posts, and it lost all 414 posts that contain a
  quotation mark, 28 more with text in them, and the end of one. It used 2,185
  posts, and none from three of the ten subreddits.
- **The published winner was Doc2Vec, on a score that can't decide it.** Each
  method is scored in its own space, so their silhouettes can't be compared.

## A better question: do the groups match the subreddits?

The subreddit of each post was never shown to the methods, so it is an outside
check. 0 is chance and 1 is a perfect match (adjusted mutual information,
averaged over all sizes, all group counts and five seeds). The longer posts
have at least 20 words after filler words and links are dropped; they come from
nine subreddits.

| Method | All 4,633 posts | 2,296 longer posts |
| --- | ---: | ---: |
| TF-IDF with SVD, the plain baseline | **0.277** | **0.342** |
| Doc2Vec | 0.215 | 0.253 |
| Word2Vec bins | 0.224 | 0.213 |
| Words in random bins | 0.141 | 0.099 |
| Sorted by length only | 0.228 | 0.043 |
| Random groups | 0.000 | not run |

Plain word counts beat both methods. The wrong loader isn't to blame: they also
win on the 2,190 published rows, 0.29 against 0.20 for Doc2Vec and 0.19 for the
bins.

On all posts, neither method did better on average than sorting posts by length.
That is because some subreddits have only short titles: whether a post has a
body at all already gives 0.34, more than any method here. Sorting by length is
ahead with 4 or 5 groups and behind both methods with 10 or 15. On longer posts
both clearly learned something about the topic, and Doc2Vec did better than the
bins.

The published groups, checked the same way, match the subreddits at 0.16 to
0.23.

## Run it

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
cd src
python 1_prepare.py            # read the export, make word lists
python 2_doc2vec.py            # Doc2Vec vectors, sizes 50, 100 and 300
python 3_word2vec_binning.py   # Word2Vec bins, and two baselines
python 4_cluster_eval.py       # group and score every setting
python 5_inspect_clusters.py --method doc2vec --dim 50 --k 4
cd .. && python -m pytest
```

This uses `data/sample_posts.csv`, 46 made-up posts. It shows that the steps
work; its scores mean nothing. For a real export, add `--csv FILE` to step 1.
`--mode blank` and `--mode shipped` repeat the two earlier versions.
`6_seed_check.py` repeats the comparison with five seeds (about five minutes on
the full data).

Scores from the full data are in `results/`.

## Limits

- The posts are not included, for the privacy of the people who wrote them.
  The numbers above can't be rerun without them.
- The subreddit is a rough stand-in for the topic. Several overlap, such as
  r/coding and r/programming.
- All settings are the original ones. Neither method was tuned, and 4,633
  short posts is little text for either.
- The published run used four workers, so it can't be repeated exactly. From
  the same words, one worker gives 0.208 for Doc2Vec and 0.150 for the bins.
  With one worker, a fixed seed and the same number of processor threads,
  two runs on the same computer agree. With another number of threads single
  rows can move, by up to 0.04 for TF-IDF; the averages move by 0.002 or less.

## Team

Khang Nguyen was the main engineer. Tanya Charan and Nirali Modi worked on
design and testing, and often committed the team's work. `HISTORY.md` lists
the old commits.
