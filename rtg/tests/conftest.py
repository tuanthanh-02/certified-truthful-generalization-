import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

# ---------------------------------------------------------------------------------------------------------
# The spend ledger is what enforces the budget caps.  On 2026-11-11 a test of the Batch API adapter called
# the real meter with fake token counts and wrote a $0.0002 row into the real ledger: harmless money, but a
# corrupted ledger is a broken cap.  This fixture is session-scoped and autouse so **no test can reach the
# real ledger**, whatever it imports or forgets to patch.  It is set before any test runs, because
# ``rtg.text.usage.Meter`` reads the path when it is first built and then caches itself.
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="session", autouse=True)
def _never_touch_the_real_spend_ledger():
    tmp = tempfile.mkdtemp(prefix="rtg-test-ledger-")
    os.environ["RTG_USAGE_LEDGER"] = os.path.join(tmp, "api_usage.jsonl")
    os.environ.setdefault("RTG_RUN_TAG", "rtg-tests")
    yield
