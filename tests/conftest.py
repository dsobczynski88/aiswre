"""Test setup.

Importing ``aiswre.core.config`` builds ``Settings``, which requires an API key and
a model. The unit tests never call a real endpoint, so placeholders are enough; a
fresh clone with no ``.env`` can then run the suite.
"""

import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_MODEL", "test-model")
