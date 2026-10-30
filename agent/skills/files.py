"""The read_file skill, for .txt files for now. E5 adds PDFs.

It has no path checks of its own on purpose: the guard_data_folder hook checks every call
before this runs (see agent/hooks.py).
"""

from ..hooks import data_path
from ..registry import skill

DEFAULT_MAX_CHARS = 4000


@skill(
    description=(
        'Read a text file from the data folder. Use it when the user asks about a local file. '
        'The path is relative to the data folder, for example "notes.txt".'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'path': {'type': 'string', 'description': 'The file, relative to the data folder.'},
            'max_chars': {
                'type': 'integer',
                'description': f'The most characters to return. Default {DEFAULT_MAX_CHARS}.',
            },
        },
        'required': ['path'],
    },
)
def read_file(path, max_chars=DEFAULT_MAX_CHARS):
    target = data_path(path)
    if target.suffix.lower() != '.txt':
        return f'Cannot read "{path}": only .txt files are supported.', True
    try:
        return target.read_text(encoding='utf-8')[:max_chars], False
    except FileNotFoundError:
        return f'There is no file "{path}" in the data folder.', True
    except (OSError, UnicodeDecodeError) as error:
        return f'Could not read "{path}": {type(error).__name__}.', True
