"""Every skill module. Importing this package registers all of them with the registry.

A new skill is a new module here with an @skill function, plus its import below.
"""

from . import clock, files, memory, search  # noqa: F401  (imported for the @skill registration)
