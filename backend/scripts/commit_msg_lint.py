"""Check that a commit message follows the project convention.

Convention (based on Conventional Commits):

    <type>(<optional scope>): <description>

    <optional body>

Rules:
- type is one of ALLOWED_TYPES
- the header has at most 72 characters
- the description starts with a lowercase letter and does not end with a period
- the header uses only ASCII characters (titles are written in English)
- if there is a body, it is separated from the header by a blank line
- body lines have at most 100 characters

Usage: uv run --project backend python backend/scripts/commit_msg_lint.py <commit message file>
"""

import re
import sys

ALLOWED_TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)
MAX_HEADER_LENGTH = 72
MAX_BODY_LINE_LENGTH = 100

# Messages created by Git or GitHub themselves are not checked.
IGNORED_PREFIXES = ("Merge ", 'Revert "', "fixup! ", "squash! ", "amend! ")

HEADER_PATTERN = re.compile(
    r"^(?P<type>[a-z]+)(\((?P<scope>[a-z0-9-]+)\))?(?P<breaking>!)?: (?P<description>.+)$"
)


def strip_comments(message: str) -> str:
    """Remove the lines Git adds starting with '#' (and everything below the scissors line)."""
    lines = []
    for line in message.splitlines():
        if line.startswith("# ------------------------ >8 ------------------------"):
            break
        if not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines).strip("\n")


def lint(message: str) -> list[str]:
    """Return the list of problems found in the message (empty list = valid)."""
    message = strip_comments(message)
    if not message.strip():
        return ["the commit message is empty"]

    lines = message.splitlines()
    header = lines[0]

    if header.startswith(IGNORED_PREFIXES):
        return []

    errors: list[str] = []
    match = HEADER_PATTERN.match(header)
    if not match:
        errors.append(
            f'header "{header}" must look like "<type>(<scope>): <description>", '
            'e.g. "feat: add the drift tool"'
        )
    else:
        if match["type"] not in ALLOWED_TYPES:
            errors.append(f'type "{match["type"]}" must be one of: {", ".join(ALLOWED_TYPES)}')
        description = match["description"]
        if not description[0].islower():
            errors.append("description must start with a lowercase letter")
        if description.endswith("."):
            errors.append("description must not end with a period")

    if len(header) > MAX_HEADER_LENGTH:
        errors.append(f"header has {len(header)} characters (maximum is {MAX_HEADER_LENGTH})")
    if not header.isascii():
        errors.append("header must use only ASCII characters (write the title in English)")

    if len(lines) > 1 and lines[1].strip():
        errors.append("leave a blank line between the header and the body")
    for number, line in enumerate(lines[2:], start=3):
        if len(line) > MAX_BODY_LINE_LENGTH:
            errors.append(
                f"line {number} has {len(line)} characters (maximum is {MAX_BODY_LINE_LENGTH})"
            )

    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: commit_msg_lint.py <commit message file>", file=sys.stderr)
        return 2

    with open(argv[1], encoding="utf-8") as file:
        errors = lint(file.read())

    for error in errors:
        print(f"commit message: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
