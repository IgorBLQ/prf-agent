import logging

import pytest

from prf_agent.trace import Trace


def test_steps_are_numbered_in_order() -> None:
    trace = Trace()

    trace.model("analyst", 12.0, tool_calls=["query"])
    trace.tool("analyst", 3.5, "query", {"years": [2019]}, 120)
    trace.model("analyst", 8.0, "300 accidents.")

    assert [(step.index, step.kind) for step in trace.steps] == [
        (1, "model"),
        (2, "tool"),
        (3, "model"),
    ]


def test_as_dicts_is_json_data() -> None:
    trace = Trace()
    trace.tool("analyst", 3.5, "query", {"years": [2019]}, 120, error="no PRF file for 2019")

    assert trace.as_dicts() == [
        {
            "index": 1,
            "role": "analyst",
            "kind": "tool",
            "duration_ms": 3.5,
            "content": "",
            "tool_calls": [],
            "tool": "query",
            "arguments": {"years": [2019]},
            "result_chars": 120,
            "error": "no PRF file for 2019",
        }
    ]


def test_every_step_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    trace = Trace()

    with caplog.at_level(logging.INFO, logger="prf_agent.trace"):
        trace.model("analyst", 12.0, tool_calls=["query", "drift_between"])
        trace.tool("analyst", 3.0, "query", {"years": [2019]}, 120)
        trace.model("analyst", 8.0, "300 accidents.")
        trace.model("analyst", 1.0, error="timed out")

    assert caplog.messages == [
        "step 1 analyst model 12 ms: calls query, drift_between",
        "step 2 analyst tool 3 ms: query({'years': [2019]}) -> 120 chars",
        "step 3 analyst model 8 ms: says '300 accidents.'",
        "step 4 analyst model 1 ms: says '' ERROR timed out",
    ]
