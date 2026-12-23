"""Read the Reddit export and turn posts into word lists.

The export is a MySQL text dump, not an ordinary CSV: every row has ten
fields, a missing value is written as \\N, and quotes, backslashes and line
breaks inside a post are escaped with a backslash. ``read_posts`` handles
that. ``read_like_first_version`` keeps the loader this project first used,
so the effect of the mistake can still be measured.
"""
import html
import re

import pandas as pd
from nltk.corpus import stopwords

FIELDS = 10
ID, TITLE, CREATED, SUBREDDIT, BODY = 0, 1, 6, 8, 9
MIN_WORDS = 3
LONG_BODY = 100

_FIELD = re.compile(r'"((?:[^"\\]|\\.)*)"|(\\N)|([^,\n"\\]*)', re.DOTALL)
_ESCAPE = re.compile(r'\\(.)', re.DOTALL)
_ESCAPE_CODES = {'n': '\n', 't': '\t', 'r': '\r', '0': '\0'}
_ONE_WORD = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_URL = re.compile(r'https?://\S+|www\.\S+')


def _unescape(text):
    return _ESCAPE.sub(lambda m: _ESCAPE_CODES.get(m[1], m[1]), text)


def parse_dump(text):
    """Return the rows of a MySQL text dump as lists of strings or None."""
    rows, row, pos = [], [], 0
    while pos < len(text):
        match = _FIELD.match(text, pos)
        quoted, null, plain = match.groups()
        if null:
            row.append(None)
        else:
            row.append(plain if quoted is None else _unescape(quoted))
        pos = match.end()
        if pos == len(text) or text[pos] == '\n':
            rows.append(row)
            row = []
        elif text[pos] != ',':
            raise ValueError(f'Unexpected character at offset {pos}')
        pos += 1
    if row:  # The text ended on a comma, so its last field is empty.
        rows.append(row + [''])
    return rows


def read_posts(path):
    """Return one row per post: id, subreddit, title and body."""
    with open(path, encoding='utf-8', newline='') as handle:
        rows = parse_dump(handle.read())
    bad = [i for i, row in enumerate(rows, 1) if len(row) != FIELDS]
    if bad:
        raise ValueError(f'{len(bad)} rows without {FIELDS} fields, '
                         f'first at row {bad[0]}')
    return pd.DataFrame({
        'id': [row[ID] for row in rows],
        'subreddit': [row[SUBREDDIT] or '' for row in rows],
        'title': [row[TITLE] or '' for row in rows],
        'body': [row[BODY] or '' for row in rows],
    })


def split_one_word_title(title):
    """Split titles like 'itWorksOnMyMachine', the r/ProgrammerHumor style."""
    return title if ' ' in title.strip() else _ONE_WORD.sub(' ', title)


def first_version_words(text, stop):
    """Word list as the first version made it."""
    text = re.sub(r'http\S+', '', text.lower())
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return [w for w in text.split() if w not in stop and len(w) > 1]


def words(text, stop):
    """Lowercase words without links, HTML codes, stopwords or letters."""
    text = _URL.sub(' ', html.unescape(html.unescape(text)))
    return first_version_words(text, stop)


def read_like_first_version(path):
    """Read the export the way the first version did.

    pandas is given one column name for ten columns, so the first nine become
    the index and only the last one, the body, is kept. Escaped quotation
    marks are not understood either, so posts with quotes and line breaks fall
    apart into fragments.
    """
    frame = pd.read_csv(path, sep=None, engine='python', on_bad_lines='skip',
                        names=['text'], header=None, encoding='utf-8')
    ids = frame.index.get_level_values(0) if frame.index.nlevels > 1 \
        else frame.index
    return pd.DataFrame({'id': ids.astype(str),
                         'text': frame['text'].to_numpy(dtype=object)})


def repeated(posts):
    """Mark reposts: same title and body, or the same long body.

    The second rule catches weekly threads, whose title changes but whose
    text is the same every time.
    """
    title = posts['title'].str.strip().str.lower()
    body = posts['body'].str.strip().str.lower()
    both = pd.DataFrame({'title': title, 'body': body}).duplicated()
    return both | (body.duplicated() & (body.str.len() >= LONG_BODY))


def prepare(path, mode='corrected', min_words=MIN_WORDS):
    """Return posts with a ``words`` column.

    Modes:
        blank    first loader, blank rows turned into the words "none"/"nan"
        shipped  first loader, blank rows dropped (the October 2025 version)
        corrected  right parsing, title plus body, no repeats or tiny posts
    """
    stop = set(stopwords.words('english'))
    posts = read_posts(path)
    if mode == 'corrected':
        text = posts['title'].map(split_one_word_title) + '\n' + posts['body']
        posts['words'] = [words(t, stop) for t in text]
        keep = ~repeated(posts) & (posts['words'].map(len) >= min_words)
        return posts.loc[keep, ['id', 'subreddit', 'words']].reset_index(
            drop=True)

    if mode not in ('blank', 'shipped'):
        raise ValueError(f'Unknown mode: {mode}')
    rows = read_like_first_version(path)
    subreddit = dict(zip(posts['id'], posts['subreddit']))
    rows['subreddit'] = rows['id'].map(subreddit).fillna('')
    missing = rows['text'].isna()
    if mode == 'shipped':
        rows = rows[~missing].copy()
    else:
        # Fields that the broken rows lack were None; empty bodies were NaN.
        filler = ['nan' if s else 'none' for s in rows['subreddit']]
        rows['text'] = rows['text'].where(~missing, pd.Series(filler))
    rows['words'] = [first_version_words(t, stop) for t in rows['text']]
    rows = rows[rows['words'].map(len) > 0]
    return rows[['id', 'subreddit', 'words']].reset_index(drop=True)
