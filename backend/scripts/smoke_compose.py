"""Ask one question to a running compose stack and check the whole path.

Start the stack with the demo model and the test data, then run this file:

    python backend/scripts/smoke_compose.py --url http://localhost:3000

It uses only the standard library, so it needs no install. The question goes through the same
path as in the browser: the web app, its proxy, the API, the orchestrator and the tools.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

QUESTION = "Quantos acidentes houve em 2019?"
#: The answer gives the rows of 2019 in backend/tests/fixtures, then the year.
NUMBERS = ["300", "2019"]
STEPS = [
    ("planner", "model"),
    ("analyst", "model"),
    ("analyst", "tool"),
    ("analyst", "model"),
    ("reviewer", "tool"),
    ("reviewer", "review"),
]


class SmokeError(Exception):
    """The stack did not behave as expected."""


def fetch(url: str, body: dict[str, Any] | None = None) -> str:
    """GET ``url``, or POST ``body`` to it as JSON."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return str(response.read().decode())
    except urllib.error.HTTPError as error:
        raise SmokeError(f"{url} answered {error.code}: {error.read().decode()[:500]}") from error
    except OSError as error:
        raise SmokeError(f"cannot reach {url}: {error}") from error


def expect(what: str, got: object, wanted: object) -> None:
    if got != wanted:
        raise SmokeError(f"{what}: expected {wanted!r}, got {got!r}")
    print(f"ok  {what}")


def smoke(url: str) -> None:
    health = json.loads(fetch(f"{url}/api/health"))
    expect("the web app reaches the API", health["backend"]["status"], "ok")
    expect("the API runs the demo model", health["backend"]["llm"], "fake")

    page = fetch(url)
    assets = re.findall(r'/_next/static/[^"\\]+\.(?:css|js)', page)
    expect("the page links its scripts and styles", bool(assets), True)
    for asset in sorted(set(assets)):
        fetch(url + asset)
    print(f"ok  {len(set(assets))} static files are served")

    reply = json.loads(fetch(f"{url}/api/chat", {"question": QUESTION}))
    expect("the answer is approved", reply["status"], "approved")
    expect("the numbers of the answer", re.findall(r"\d+", reply["answer"]), NUMBERS)
    expect("the trace", [(step["role"], step["kind"]) for step in reply["trace"]], STEPS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running compose stack.")
    parser.add_argument("--url", default="http://localhost:3000", help="where the web app is")
    url = parser.parse_args().url.rstrip("/")
    try:
        smoke(url)
    except SmokeError as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
