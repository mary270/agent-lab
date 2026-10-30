"""The clock skill: the current time in a timezone (from E1, now registered with @skill).

A tool has two halves:
- a definition (name, description, JSON schema), which is sent to Claude so it knows the
  tool exists and what arguments to give
- a Python function, which only this program runs. Claude never runs code: it asks, and
  the loop calls the function and sends back the result
"""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..registry import skill


@skill(
    description=(
        'Get the current date and time in one timezone. Use it whenever the user asks what '
        'time or date it is somewhere. Call it once per timezone.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'timezone': {
                'type': 'string',
                'description': 'An IANA timezone name, for example "Asia/Tokyo" or "Europe/London".',
            }
        },
        'required': ['timezone'],
    },
)
def get_current_time(timezone):
    """The time in the timezone, or an error message the model can read and fix."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f'Unknown timezone "{timezone}". Use an IANA name such as "Asia/Tokyo".', True
    return now.strftime('%A %d %B %Y, %H:%M:%S (%Z, UTC%z)'), False
