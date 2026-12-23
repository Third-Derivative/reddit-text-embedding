"""Reading the export and making word lists."""
from pathlib import Path

import pytest

from textdata import (parse_dump, prepare, read_posts, split_one_word_title,
                      words)

SAMPLE = Path(__file__).parent.parent / 'data' / 'sample_posts.csv'


def row(ident, title, body, subreddit='python'):
    """One row in the MySQL text dump format."""
    def quote(text):
        for old, new in (('\\', '\\\\'), ('"', '\\"'), ('\n', '\\\n')):
            text = text.replace(old, new)
        return f'"{text}"'
    null = '\\N'
    return ','.join([quote(ident), quote(title), null, null, null, null,
                     '"1757000000"', null, quote(subreddit), quote(body)])


@pytest.fixture
def dump(tmp_path):
    """Six posts, two of them with quotation marks and line breaks."""
    path = tmp_path / 'dump.csv'
    path.write_text('\n'.join([
        row('p1', 'Sorting algorithms compared', 'Quick sort beats bubble '
            'sort easily'),
        row('p2', 'Learning Rust slowly', 'First week was hard.\n\nSecond '
            'week, "ownership" clicked'),
        row('p3', 'Phone maker delays folding model', ''),
        row('p4', 'itWorksOnMyMachine', ''),
        row('p5', 'Phone maker delays folding model ', ''),
        row('p6', 'Notes on tests', 'He said "hi"\n\nplain line\n\nanother'),
    ]) + '\n', encoding='utf-8')
    return path


def test_every_field_survives_the_dump(dump):
    posts = read_posts(dump)
    assert posts['id'].tolist() == ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']
    assert posts['body'][1] == ('First week was hard.\n\nSecond week, '
                                '"ownership" clicked')
    assert set(posts['subreddit']) == {'python'}


def test_null_is_not_the_letter_n():
    assert parse_dump('"N",\\N\n') == [['N', None]]


def test_last_row_survives_an_empty_field_at_the_end():
    assert parse_dump('"a","b"\n"c",') == [['a', 'b'], ['c', '']]
    assert parse_dump('"a",\n') == [['a', '']]


def test_broken_dump_is_refused(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('"a","b"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='10 fields'):
        read_posts(path)


def test_corrected_mode_keeps_titles_and_drops_repeats(dump):
    posts = prepare(dump, min_words=2)
    assert posts['id'].tolist() == ['p1', 'p2', 'p3', 'p4', 'p6']
    assert posts['words'][0][:3] == ['sorting', 'algorithms', 'compared']
    assert posts['words'][3] == ['works', 'machine']


def test_first_version_lost_titles_and_broken_rows(dump):
    posts = prepare(dump, 'shipped')
    assert 'algorithms' not in sum(posts['words'], [])
    assert 'p1' in posts['id'].tolist()
    assert len(posts) < 6


def test_blank_rows_became_words(dump):
    blank = prepare(dump, 'blank')['words'].tolist()
    assert ['nan'] in blank and ['none'] in blank


def test_words_ignore_links_codes_and_stopwords():
    assert words('See https://a.example/x &amp; the C code &#x200B;',
                 {'the'}) == ['see', 'code']


def test_only_one_word_titles_are_split():
    assert split_one_word_title('deployLikeAHero') == 'deploy Like A Hero'
    assert split_one_word_title('My iPhone broke') == 'My iPhone broke'


def test_sample_has_ten_subreddits_and_no_real_ids():
    posts = read_posts(SAMPLE)
    assert posts['subreddit'].nunique() == 10
    assert posts['id'].str.startswith('sample').all()
