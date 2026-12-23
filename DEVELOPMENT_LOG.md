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
