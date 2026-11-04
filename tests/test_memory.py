"""Tests for memory (E4). A fake client stands in for the model.

The vector tests use the real embedding model, because the point is that meaning is matched.
It downloads once and is cached, so after that they need no network.
"""

import json
from types import SimpleNamespace

import main
from agent import hooks
from agent.loop import run_agent, trim_history
from agent.skills.memory import MAX_DISTANCE, recall, remember, save_note, search_notes


def text_reply(text='Done.'):
    return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=text)])


def tool_reply(name, arguments):
    call = SimpleNamespace(type='tool_use', id='call_1', name=name, input=arguments)
    return SimpleNamespace(stop_reason='tool_use', content=[call])


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        self.sent.append(list(kwargs['messages']))
        return self.replies.pop(0) if self.replies else text_reply()


# In-context memory


def test_the_history_carries_earlier_questions_to_the_model():
    client = FakeClient()
    history = []

    for question in ['My name is Maryam.', 'Second', 'Third', 'Fourth', 'Fifth', 'What is my name?']:
        run_agent(question, client=client, history=history, verbose=False)

    assert client.sent[-1][0]['content'] == 'My name is Maryam.'
    assert len(client.sent[-1]) == 11  # 6 questions and 5 answers


def test_max_history_makes_the_model_forget():
    client = FakeClient()
    history = []

    for question in ['My name is Maryam.', 'Second', 'Third', 'Fourth', 'What is my name?']:
        run_agent(question, client=client, history=history, max_history=4, verbose=False)

    seen = str(client.sent[-1])
    assert 'Maryam' not in seen
    assert 'What is my name?' in seen


def test_trimming_never_leaves_a_tool_result_without_its_tool_use():
    messages = [
        {'role': 'user', 'content': 'old question'},
        {'role': 'assistant', 'content': [SimpleNamespace(type='tool_use')]},
        {'role': 'user', 'content': [{'type': 'tool_result'}]},
        {'role': 'assistant', 'content': [SimpleNamespace(type='text')]},
        {'role': 'user', 'content': 'new question'},
    ]

    trim_history(messages, 3)

    assert [m['content'] for m in messages] == ['new question']


def test_without_history_each_question_starts_fresh():
    client = FakeClient()

    run_agent('One', client=client, verbose=False)
    run_agent('Two', client=client, verbose=False)

    assert len(client.sent[-1]) == 1


# Key-value memory


def test_a_fact_is_saved_to_disk_and_read_back():
    assert remember('User Name', 'Maryam') == ('Saved "user name".', False)
    assert recall('user  name') == ('Maryam', False)


def test_a_key_matches_with_underscores_or_hyphens():
    remember('lab start year', '2020')

    assert recall('lab_start_year')[0] == '2020'
    assert recall('Lab-Start-Year')[0] == '2020'


def test_saving_again_replaces_the_value():
    remember('city', 'Lahore')
    remember('city', 'Karachi')

    assert recall('city')[0] == 'Karachi'


def test_recall_of_an_unknown_key_lists_the_saved_keys():
    remember('city', 'Lahore')

    output, is_error = recall('country')

    assert is_error is False
    assert 'city' in output


def test_an_empty_key_is_an_error():
    assert remember('  ', 'x')[1] is True


# Vector memory


def test_a_question_in_other_words_finds_the_right_note():
    save_note('My supervisor prefers the Adam optimizer for image classifiers.')
    save_note('The lab meeting is every Tuesday at 3 pm in room 204.')

    output, is_error = search_notes('Which optimiser does my advisor like?', k=1)

    assert is_error is False
    assert 'Adam' in output
    assert 'distance' in output


def test_an_unrelated_question_finds_nothing():
    save_note('The lab meeting is every Tuesday at 3 pm in room 204.')
    save_note('I am allergic to peanuts.')

    assert search_notes('What is the capital of France?') == ('No note is close enough to that question.', False)
    assert MAX_DISTANCE < 1.85  # the distance this kind of question gets


def test_no_notes_yet_and_an_empty_note():
    assert search_notes('anything') == ('There are no saved notes.', False)
    assert save_note('   ')[1] is True


def test_notes_are_still_there_for_a_new_client():
    save_note('I am allergic to peanuts.')

    assert 'peanuts' in search_notes('What food should I avoid?')[0]


# Logging


def test_the_log_says_which_memory_was_used():
    client = FakeClient(tool_reply('remember', {'key': 'city', 'value': 'Lahore'}), text_reply())

    run_agent('Remember my city', client=client, verbose=False)

    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[0])
    assert line['memory'] == 'key-value'


def test_other_tools_have_no_memory_field():
    client = FakeClient(tool_reply('get_current_time', {'timezone': 'UTC'}), text_reply())

    run_agent('Time?', client=client, verbose=False)

    assert 'memory' not in json.loads(hooks.LOG_FILE.read_text(encoding='utf-8'))


# The chat


def test_a_failed_question_does_not_end_the_chat(monkeypatch, capsys):
    questions = iter(['First', 'Second', ''])
    seen = []

    def fake_run_agent(question, history, **options):
        seen.append(len(history))
        history.append({'role': 'user', 'content': question})
        if question == 'First':
            raise RuntimeError('Groq answered 500')
        return 'Answer two'

    monkeypatch.setattr('builtins.input', lambda prompt: next(questions))
    monkeypatch.setattr(main, 'run_agent', fake_run_agent)

    main.chat(max_history=None, use_tools=True)

    assert seen == [0, 0]  # the failed question was taken out of the history
    output = capsys.readouterr().out
    assert 'failed' in output
    assert 'Answer two' in output
