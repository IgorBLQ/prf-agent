from pathlib import Path

from prf_agent.data import Dataset
from prf_agent.demo import DemoChat
from prf_agent.llm import Message, ToolCall
from prf_agent.orchestrator import Orchestrator
from prf_agent.tools import Registry

SYSTEM = Message("system", "... Years with data: 2018, 2019. Call the tools you need ...")
TOOLS = [{"type": "function", "function": {"name": "query"}}]


def test_as_planner_it_plans_a_count_of_the_latest_year() -> None:
    reply = DemoChat().chat([SYSTEM, Message("user", "Q")], [])

    assert reply.content == "1. query years=[2019]\n2. answer with the total"


def test_as_analyst_it_calls_query_then_answers_with_the_total() -> None:
    first = DemoChat().chat([SYSTEM, Message("user", "Q")], TOOLS)
    result = Message("tool", '{"total": 300}', tool_name="query")
    second = DemoChat().chat([SYSTEM, Message("user", "Q"), first, result], TOOLS)

    assert first.tool_calls == (ToolCall("query", {"years": [2019]}),)
    assert second.content == "The PRF recorded 300 accidents on federal highways in 2019."


def test_a_failed_query_is_reported() -> None:
    result = Message("tool", '{"error": "no PRF file for 2019"}', tool_name="query")

    reply = DemoChat().chat([SYSTEM, result], TOOLS)

    assert reply.content == "The query failed: no PRF file for 2019"


def test_without_years_it_says_there_is_no_data() -> None:
    assert DemoChat().chat([Message("system", "Years with data: none.")], TOOLS).content == (
        "There is no PRF data to answer with."
    )
    assert DemoChat().chat([], TOOLS).content == "There is no PRF data to answer with."


def test_its_answers_pass_the_real_reviewer(dataset: Dataset) -> None:
    outcome = Orchestrator(DemoChat(), Registry(dataset)).run("Quantos acidentes houve?")

    assert outcome.status == "approved"
    assert outcome.answer == "The PRF recorded 300 accidents on federal highways in 2019."


def test_with_no_data_it_says_so_and_passes_review(tmp_path: Path) -> None:
    outcome = Orchestrator(DemoChat(), Registry(Dataset(tmp_path))).run("Q")

    assert outcome.status == "approved"
    assert outcome.answer == "There is no PRF data to answer with."
