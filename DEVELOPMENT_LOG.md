# Development log

## 2026-12-22

- Rebuilt the published word lists from the export: identical, all 2,190 rows.
  Scoring the published vectors again gives the published numbers.
- Found that the loader read only the last of ten fields, and wrote a reader
  for the MySQL dump format. Titles, and posts with quotation marks, are back.
- Titles such as "itWorksOnMyMachine" are split into words. Reposts, weekly
  threads with the same text and posts under three words are left out.
- Added an outside check (match with subreddits), two baselines, a check
  against post length, and a run over five seeds.
- Everything uses one worker and a fixed seed. Doc2Vec still changed from run
  to run, because gensim seeds part of it with Python's `hash()`; it now uses a
  fixed hash.
- Removed the posts, for privacy, and added a made-up sample file.
- Removed the saved models, vectors and labels (about 73 MB): the scripts make
  them again, and opening a pickle from a stranger is not safe.
- Removed the plots, which showed the uncorrected results. The plotting step is
  gone; the seed check took its number.
- Dropped "fixed" and "robust" from the file names.
- Added tests.

## 2026-12-23: faster steps

- On the full export and a four-core machine, step 2 went from 49 to 22 seconds
  and step 4 from 35 to 14. Every saved file is the same, byte for byte.
- Step 2 trains the three sizes side by side, one worker each. Step 4 works out
  the distances between posts once per method instead of once per score, and
  runs the methods side by side.
- In step 4 each process gets one thread. Without that limit the processes
  fought over the cores and the step took four and a half minutes.

## 2026-12-23: every number checked a second way

- Row counts, silhouettes and matches with the subreddits were worked out again
  with separate code. All agree, for the blank, published and corrected runs.
- Of the 8,394 rows without text only 2,351 were posts. The other 6,043 were
  pieces of posts that the loader broke apart.
- The loader also lost 28 posts that have text and no quotation mark.
- "Neither method beat sorting by length" holds for the average, not for every
  number of groups. The README now says where it holds.
- New yardstick: "has a body or not" scores 0.34 on all posts, above every
  method.
- Plain counts win on the published rows too, so the win doesn't come from the
  corrected loader.
- A dump that ends on an empty field lost its last row. It no longer does. The
  real export doesn't end that way.

## What went wrong, and next time

In the class version:

- The loader read one of ten columns, so every title was dropped, and posts
  with quotation marks fell apart. Nothing complained.
- Methods were compared by silhouette, which measures each one in its own
  space and can't rank them.
- Blank posts became the words "none" and "nan", and made a neat group.

Next time:

- Print ten rows after loading and read them before doing anything else.
- Pick an outside check, here the subreddit, before looking at any score.
- Include a random baseline and a simple one from the start.
- Run several seeds before saying that one method is better.
