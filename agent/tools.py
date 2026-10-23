"""The agent's tools. E1 has one: the current time in a timezone.

A tool has two halves:
- a definition (name, description, JSON schema), which is sent to Claude so it knows the
  tool exists and what arguments to give
- a Python function, which only this program runs. Claude never runs code: it asks, and
  the loop calls the function and sends back the result
"""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

GET_CURRENT_TIME = {
    'name': 'get_current_time',
    'description': (
        'Get the current date and time in one timezone. Use it whenever the user asks what '
        'time or date it is somewhere. Call it once per timezone.'
    ),
    'input_schema': {
        'type': 'object',
        'properties': {
            'timezone': {
                'type': 'string',
                'description': 'An IANA timezone name, for example "Asia/Tokyo" or "Europe/London".',
            }
        },
        'required': ['timezone'],
    },
}


def get_current_time(timezone):
    """The time in the timezone, or an error message the model can read and fix."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f'Unknown timezone "{timezone}". Use an IANA name such as "Asia/Tokyo".', True
    return now.strftime('%A %d %B %Y, %H:%M:%S (%Z, UTC%z)'), False


# What the loop sends to Claude, and the function to run for each tool name.
TOOLS = [GET_CURRENT_TIME]
FUNCTIONS = {'get_current_time': get_current_time}
