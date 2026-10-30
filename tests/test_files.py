"""Tests for the file plugin (E5). data/kestrel_report.pdf is a made-up 4-page sample report."""

import json
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from agent import hooks
from agent.loop import run_agent
from agent.skills import files
from agent.skills.files import chunks, index_file, read_file
from agent.skills.memory import save_note, search_notes

PDF = 'kestrel_report.pdf'


@pytest.fixture
def data_folder(monkeypatch, tmp_path):
    """An empty data folder, for files the sample report cannot cover."""
    monkeypatch.setattr(hooks, 'DATA_DIR', tmp_path)
    return tmp_path


class FakeClient:
    """Asks for one tool call, then answers."""

    def __init__(self, name, arguments):
        self.call = SimpleNamespace(type='tool_use', id='call_1', name=name, input=arguments)
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        self.sent.append(list(kwargs['messages']))
        if len(self.sent) == 1:
            return SimpleNamespace(stop_reason='tool_use', content=[self.call])
        return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='Done.')])


def logged():
    return [json.loads(line) for line in hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()]


# Reading


def test_a_pdf_is_read_with_page_markers():
    output, is_error = read_file(PDF)

    assert is_error is False
    for number in (1, 2, 3, 4):
        assert f'[page {number}]' in output


def test_the_fact_is_only_on_page_3():
    pages = [read_file(PDF, page=number)[0] for number in (1, 2, 3, 4)]

    assert [('94.7' in page) for page in pages] == [False, False, True, False]
    assert pages[2].startswith('[page 3]')


def test_a_page_that_does_not_exist_is_an_error():
    output, is_error = read_file(PDF, page=9)

    assert is_error is True
    assert 'It has 4 page(s)' in output


def test_a_long_file_is_cut_and_says_so():
    output, is_error = read_file(PDF, max_chars=50)

    assert is_error is False
    assert 'Cut at 50 characters' in output


def test_text_files_still_work_and_have_no_page_marker():
    output, is_error = read_file('notes.txt')

    assert is_error is False
    assert 'Attention Is All You Need' in output
    assert '[page' not in output


def test_an_unsupported_type_is_a_clear_error():
    assert read_file('photo.png') == ('Cannot read "photo.png": only .txt and .pdf files are supported.', True)


def test_a_missing_pdf_is_an_error():
    assert read_file('nothing.pdf') == ('There is no file "nothing.pdf" in the data folder.', True)


def test_a_broken_pdf_is_an_error_not_a_crash(data_folder):
    (data_folder / 'broken.pdf').write_bytes(b'this is not a pdf')

    output, is_error = read_file('broken.pdf')

    assert is_error is True
    assert 'Could not read' in output


def test_a_pdf_with_no_text_says_it_may_be_scanned(data_folder):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(data_folder / 'scan.pdf')

    output, is_error = read_file('scan.pdf')

    assert is_error is True
    assert 'scanned' in output


# The guard


@pytest.mark.parametrize('tool', ['read_file', 'index_file'])
def test_path_traversal_is_refused_and_logged(tool):
    client = FakeClient(tool, {'path': '../../etc/passwd'})

    assert run_agent('Read it', client=client, verbose=False) == 'Done.'

    result = client.sent[-1][-1]['content'][0]
    assert result['is_error'] is True
    assert 'Blocked' in result['content']
    assert logged()[0]['status'] == 'blocked'


# Chunks and search


def test_chunks_overlap_and_lose_nothing():
    text = ''.join(str(n % 10) for n in range(2500))

    pieces = chunks(text)

    assert all(len(piece) <= files.CHUNK_CHARS for piece in pieces)
    assert pieces[0][-files.CHUNK_OVERLAP :] == pieces[1][: files.CHUNK_OVERLAP]
    assert pieces[-1].endswith(text[-1])


def test_a_short_text_is_one_chunk():
    assert chunks('short') == ['short']


def test_an_indexed_pdf_is_found_by_meaning_with_its_page():
    assert index_file(PDF) == (f'Indexed "{PDF}": 4 chunks from 4 page(s).', False)

    output, _ = search_notes('What accuracy did the best run reach?', k=1)

    assert '94.7' in output
    assert f'from {PDF}, page 3' in output


def test_indexing_twice_adds_nothing_new():
    index_file(PDF)
    index_file(PDF)

    output, _ = search_notes('What accuracy did the best run reach?', k=5)

    assert output.count('94.7') == 1


def test_a_plain_note_shows_no_source():
    save_note('I am allergic to peanuts.')

    assert 'from' not in search_notes('What food should I avoid?')[0]


def test_indexing_is_logged_as_vector_memory():
    run_agent('Index it', client=FakeClient('index_file', {'path': PDF}), verbose=False)

    assert logged()[0]['memory'] == 'vector'
