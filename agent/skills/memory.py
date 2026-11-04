"""E4: long-term memory skills. Both survive a restart, unlike the conversation itself.

Key-value (remember, recall): exact facts in memory/facts.json. Fast and certain, but the
model has to ask with the right key.

Vector (save_note, search_notes): free text in a local ChromaDB. Each note becomes an embedding
(a list of numbers for its meaning), so a question in other words still finds it. It always
returns the closest notes, even when none is relevant, so MAX_DISTANCE cuts off the bad ones.
"""

import json
import uuid
from pathlib import Path

from ..registry import skill

ROOT = Path(__file__).resolve().parents[2]
FACTS_FILE = ROOT / 'memory' / 'facts.json'
CHROMA_DIR = ROOT / 'chroma'
COLLECTION = 'notes'
MAX_NOTES = 5
# Squared L2 distance: lower is closer. Measured on my notes: paraphrases scored 0.95 to 1.56,
# and an unrelated question's closest note scored 1.85.
MAX_DISTANCE = 1.7


def clean_key(key):
    return ' '.join(str(key).lower().replace('_', ' ').replace('-', ' ').split())


def read_facts():
    return json.loads(FACTS_FILE.read_text(encoding='utf-8')) if FACTS_FILE.exists() else {}


@skill(
    description=(
        'Save one exact fact under a short key, for later sessions. Use it when the user states '
        'a fact about themselves or asks you to remember something short, such as a name.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'key': {'type': 'string', 'description': 'A short label, for example "user name".'},
            'value': {'type': 'string', 'description': 'The fact to save.'},
        },
        'required': ['key', 'value'],
    },
)
def remember(key, value):
    key = clean_key(key)
    if not key:
        return 'The key is empty.', True
    facts = read_facts()
    facts[key] = value
    FACTS_FILE.parent.mkdir(exist_ok=True)
    FACTS_FILE.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding='utf-8')
    return f'Saved "{key}".', False


@skill(
    description=(
        'Look up a fact saved with remember, by its key. Use it before saying you do not know '
        'something about the user. If the key is not found, it lists the keys that exist.'
    ),
    input_schema={
        'type': 'object',
        'properties': {'key': {'type': 'string', 'description': 'The label the fact was saved under.'}},
        'required': ['key'],
    },
)
def recall(key):
    facts = read_facts()
    key = clean_key(key)
    if key in facts:
        return facts[key], False
    return f'Nothing saved under "{key}". Saved keys: {", ".join(facts) or "none"}.', False


def source_label(metadata):
    """Where a chunk of a file came from. Notes saved with save_note have no source."""
    if not metadata:
        return ''
    page = metadata.get('page')
    return f", from {metadata['source']}" + (f', page {page}' if page else '')


def notes_collection():
    import chromadb  # imported here because it is slow to load and most runs do not need it

    return chromadb.PersistentClient(path=str(CHROMA_DIR)).get_or_create_collection(COLLECTION)


@skill(
    description=(
        'Save a longer note for later sessions, to be found by meaning. Use it for details, '
        'preferences or findings that are too long for one key.'
    ),
    input_schema={
        'type': 'object',
        'properties': {'text': {'type': 'string', 'description': 'The note to save.'}},
        'required': ['text'],
    },
)
def save_note(text):
    text = (text or '').strip()
    if not text:
        return 'The note is empty.', True
    notes_collection().add(ids=[uuid.uuid4().hex], documents=[text])
    return 'Note saved.', False


@skill(
    description=(
        'Search saved notes by meaning, so the words do not have to match. Use it when the user '
        'asks about something they may have told you in an earlier session.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'query': {'type': 'string', 'description': 'What to look for.'},
            'k': {'type': 'integer', 'description': f'How many notes, 1 to {MAX_NOTES}. Default 3.'},
        },
        'required': ['query'],
    },
)
def search_notes(query, k=3):
    collection = notes_collection()
    if collection.count() == 0:
        return 'There are no saved notes.', False
    k = max(1, min(int(k), MAX_NOTES, collection.count()))
    found = collection.query(query_texts=[query], n_results=k)
    rows = zip(found['documents'][0], found['metadatas'][0], found['distances'][0])
    lines = [
        f'- {note} (distance {distance:.2f}{source_label(metadata)})'
        for note, metadata, distance in rows
        if distance <= MAX_DISTANCE
    ]
    return '\n'.join(lines) if lines else 'No note is close enough to that question.', False
