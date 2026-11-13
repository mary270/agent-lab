"""Week 5a: the two messages that pass between the supervisor and its workers.

Agents talking in free text is how multi-agent systems go wrong: one agent writes "I think
the RunBoard one should do it" and the next has to guess what that means. So every hand-off
here is a Pydantic model. The model's output is validated against it, and anything that does
not fit is rejected before another agent acts on it.

    user request -> supervisor -> RouteDecision -> worker -> WorkerResult -> user

ask_structured() is how a model is made to produce one: it must call a tool whose input
schema is the Pydantic model. If the call does not validate, the error is sent back and the
model gets one more try.
"""

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

# Enough for a decision or a short report. These calls never write long text.
MAX_TOKENS = 600


class RouteDecision(BaseModel):
    """The supervisor's decision: which worker does the task, and what exactly it must do."""

    worker: Literal['runboard', 'research'] = Field(description='The one worker that will do the task.')
    instructions: str = Field(
        min_length=10,
        description=(
            'The task for the worker, complete on its own. The worker does not see the user\'s '
            'message, so copy every name, number and detail it needs.'
        ),
    )
    success_criteria: str = Field(
        min_length=5, description='How to tell the task is done, in one sentence the worker can check.'
    )


class WorkerResult(BaseModel):
    """A worker's report: the result itself, not the worker's whole transcript."""

    status: Literal['done', 'failed', 'needs_user'] = Field(
        description=(
            'done: the success criteria are met. failed: a tool error or missing data stopped the '
            'task. needs_user: a value only the user can give is missing, or the user refused a step.'
        )
    )
    summary: str = Field(
        min_length=1,
        description=(
            'The answer itself, as the user should read it: the facts, names and numbers that were '
            'asked for. Not a description of what you did. "Listed the top runs" is wrong; the runs '
            'with their accuracy is right. Leave out your steps and reasoning.'
        ),
    )
    artifacts: list[str] = Field(
        default_factory=list,
        description='Things the task produced or used that the user can open: URLs, run ids, file names.',
    )


class StructuredOutputError(RuntimeError):
    """The model did not produce a valid message, even after the retry."""


def explain(error):
    """A validation error as one line per field, for the model to correct."""
    return '; '.join(f'{".".join(str(part) for part in item["loc"]) or "input"}: {item["msg"]}' for item in error.errors())


def ask_structured(client, model, contract, tool_name, system, prompt, retries=1):
    """Make the model answer with one `contract` (a Pydantic class), validated.

    The model is forced to call a tool whose input schema is the contract, which is the most
    reliable way to get JSON in a known shape from any provider. A call that does not
    validate goes back to the model with the reason, at most `retries` more times.
    """
    tool = {
        'name': tool_name,
        'description': contract.__doc__.strip(),
        'input_schema': contract.model_json_schema(),
    }
    messages = [{'role': 'user', 'content': prompt}]
    problem = 'no attempt was made'
    for _ in range(retries + 1):
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=[tool],
            tool_choice={'type': 'tool', 'name': tool_name},
            messages=messages,
        )
        call = next((block for block in response.content if block.type == 'tool_use'), None)
        messages.append({'role': 'assistant', 'content': response.content})
        if call is None:
            problem = f'the model answered in text instead of calling {tool_name}'
            messages.append({'role': 'user', 'content': f'Call the {tool_name} tool. Do not answer in text.'})
            continue
        try:
            return contract.model_validate(call.input)
        except ValidationError as error:
            problem = explain(error)
            # The correction is a tool_result, so the model sees which call it answers.
            messages.append(
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'tool_result',
                            'tool_use_id': call.id,
                            'content': f'Not valid: {problem}. Call {tool_name} again with corrected values.',
                            'is_error': True,
                        }
                    ],
                }
            )
    raise StructuredOutputError(f'No valid {contract.__name__} after {retries + 1} tries: {problem}')
