from pathlib import Path

import pytest
from commit_msg_lint import lint, main


@pytest.mark.parametrize(
    "message",
    [
        "feat: call prf-qa checks as a tool",
        "test(agents): stop the analyst at the step limit",
        "feat!: rename the chat endpoint",
        "docs: explain the tests\n\nAdds the test pyramid to the README.",
        "Merge pull request #19 from IgorBLQ/chore/scaffold",
        'Revert "feat: call prf-qa checks as a tool"',
        "fix: short title\n\n# Please enter the commit message for your changes.",
        "fix: title\n\nbody\n# ------------------------ >8 ------------------------\n" + "x" * 200,
    ],
)
def test_valid_messages(message: str) -> None:
    assert lint(message) == []


@pytest.mark.parametrize(
    ("message", "expected_error"),
    [
        ("", "empty"),
        ("# only a comment", "empty"),
        ("update stuff", "must look like"),
        ("fixed: something", 'type "fixed"'),
        ("fix: Parse the tool calls", "lowercase"),
        ("fix: parse the tool calls.", "period"),
        ("fix: corrige a chamada da função", "ASCII"),
        ("fix: " + "a" * 80, "maximum is 72"),
        ("fix: title\nbody without blank line", "blank line"),
        ("fix: title\n\n" + "b" * 101, "line 3"),
    ],
)
def test_invalid_messages(message: str, expected_error: str) -> None:
    errors = lint(message)

    assert any(expected_error in error for error in errors), errors


def test_main_accepts_a_valid_message_file(tmp_path: Path) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text("ci: lint commit messages\n", encoding="utf-8")

    assert main(["commit_msg_lint.py", str(message_file)]) == 0


def test_main_reports_errors_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    message_file = tmp_path / "COMMIT_EDITMSG"
    message_file.write_text("update stuff\n", encoding="utf-8")

    assert main(["commit_msg_lint.py", str(message_file)]) == 1
    assert "must look like" in capsys.readouterr().err


def test_main_without_a_file_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["commit_msg_lint.py"]) == 2
    assert "usage" in capsys.readouterr().err
