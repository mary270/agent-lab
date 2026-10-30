"""E5: the file plugin. read_file and index_file, for .txt and .pdf files in ./data.

Neither has path checks of its own on purpose: the guard_data_folder hook checks every "path"
argument before they run (see agent/hooks.py).
"""

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from ..hooks import data_path
from ..registry import skill
from . import memory

DEFAULT_MAX_CHARS = 4000
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150


class ReadError(Exception):
    """A problem the model can read and act on."""


def read_pages(path):
    """The file as [(page number, text), ...]. A .txt file is one page, numbered 0."""
    target = data_path(path)
    kind = target.suffix.lower()
    if kind not in ('.txt', '.pdf'):
        raise ReadError(f'Cannot read "{path}": only .txt and .pdf files are supported.')
    try:
        if kind == '.txt':
            return [(0, target.read_text(encoding='utf-8'))]
        pages = [(n, page.extract_text() or '') for n, page in enumerate(PdfReader(target).pages, start=1)]
    except FileNotFoundError:
        raise ReadError(f'There is no file "{path}" in the data folder.') from None
    except (OSError, UnicodeDecodeError, PyPdfError, ValueError, KeyError) as error:
        raise ReadError(f'Could not read "{path}": {type(error).__name__}.') from None
    if not any(text.strip() for _, text in pages):
        raise ReadError(f'"{path}" has no text to extract. It may be a scanned PDF.')
    return pages


def as_text(pages):
    return '\n\n'.join(f'[page {number}]\n{text}' if number else text for number, text in pages)


@skill(
    description=(
        'Read a .txt or .pdf file from the data folder. The path is relative to the data folder, '
        'for example "notes.txt". PDF text is marked with [page N]: cite the page you used. '
        'Use page to read one page of a long PDF.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'path': {'type': 'string', 'description': 'The file, relative to the data folder.'},
            'max_chars': {
                'type': 'integer',
                'description': f'The most characters to return. Default {DEFAULT_MAX_CHARS}.',
            },
            'page': {'type': 'integer', 'description': 'Read only this page of a PDF, counting from 1.'},
        },
        'required': ['path'],
    },
)
def read_file(path, max_chars=DEFAULT_MAX_CHARS, page=None):
    try:
        pages = read_pages(path)
    except ReadError as error:
        return str(error), True
    if page is not None:
        chosen = [p for p in pages if p[0] == page]
        if not chosen:
            return f'"{path}" has no page {page}. It has {len(pages)} page(s).', True
        pages = chosen
    text = as_text(pages)
    if len(text) > max_chars:
        return f'{text[:max_chars]}\n\n[Cut at {max_chars} characters. Use page to read further.]', False
    return text, False


def chunks(text):
    """Overlapping pieces, so a sentence cut at one edge is whole in the next piece."""
    step = CHUNK_CHARS - CHUNK_OVERLAP
    return [text[start : start + CHUNK_CHARS] for start in range(0, max(len(text) - CHUNK_OVERLAP, 1), step)]


@skill(
    description=(
        'Add a .txt or .pdf file from the data folder to the notes, so search_notes can find '
        'passages in it by meaning. Use it for long files. Indexing a file again replaces it.'
    ),
    input_schema={
        'type': 'object',
        'properties': {'path': {'type': 'string', 'description': 'The file, relative to the data folder.'}},
        'required': ['path'],
    },
)
def index_file(path):
    try:
        pages = read_pages(path)
    except ReadError as error:
        return str(error), True
    ids, documents, metadatas = [], [], []
    for number, text in pages:
        for position, chunk in enumerate(chunks(text)):
            if chunk.strip():
                ids.append(f'{path}:{number}:{position}')
                documents.append(chunk)
                metadatas.append({'source': path, 'page': number})
    memory.notes_collection().upsert(ids=ids, documents=documents, metadatas=metadatas)
    return f'Indexed "{path}": {len(ids)} chunks from {len(pages)} page(s).', False
