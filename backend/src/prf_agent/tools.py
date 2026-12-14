"""prf-qa checks and drift measures as typed tools that a chat model can call.

Each tool has a Pydantic model for its arguments and one for its result. The argument model
becomes the JSON schema the model sees in Ollama's ``tools`` parameter, and the result, as JSON,
is what goes back to the model. Floats are rounded to 4 places: enough for any answer, and the
reviewer compares the numbers of an answer with these.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

import pandas as pd
from prf_qa import adwin, drift, report
from prf_qa.checks import run_checks
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from prf_agent.data import Dataset, YearNotAvailableError

FIRST_YEAR = 2007
LAST_YEAR = 2100
MAX_YEARS = 20
DIGITS = 4

Year = Annotated[int, Field(ge=FIRST_YEAR, le=LAST_YEAR)]
Level = Literal["none", "moderate", "high"]


class Args(BaseModel):
    """Arguments of a tool: unknown fields are an error, not something to ignore."""

    model_config = ConfigDict(extra="forbid")


class YearsArgs(Args):
    years: list[Year] = Field(
        min_length=1,
        max_length=MAX_YEARS,
        description="Years of the PRF accident data, such as [2019, 2020].",
    )


class DriftArgs(Args):
    before: Year = Field(description="The earlier year, such as 2019.")
    after: Year = Field(description="The later year, such as 2020.")

    @model_validator(mode="after")
    def different_years(self) -> Self:
        if self.before == self.after:
            raise ValueError("before and after must be different years")
        return self


class RuleOutcome(BaseModel):
    rule: str
    description: str
    failures: int
    share: float
    passed: bool


class YearQuality(BaseModel):
    year: int
    rows: int
    rules: list[RuleOutcome]


class QualityResult(BaseModel):
    years: list[YearQuality]


class ColumnDrift(BaseModel):
    column: str
    method: Literal["psi", "ks"]
    value: float
    level: Level


class DriftResult(BaseModel):
    before: int
    after: int
    drifted: list[str] = Field(description="Columns with moderate or high drift.")
    columns: list[ColumnDrift]


class ChangePoint(BaseModel):
    series: str
    date: str
    mean_before: float
    mean_after: float


class ChangesResult(BaseModel):
    years: list[int]
    changes: list[ChangePoint]


class ReportResult(BaseModel):
    years: list[int]
    markdown: str


def quality_check(dataset: Dataset, args: YearsArgs) -> QualityResult:
    years = []
    for year, frame in dataset.years(args.years).items():
        rules = [
            RuleOutcome(
                rule=result.rule.name,
                description=result.rule.description,
                failures=result.failures,
                share=round(result.share, DIGITS),
                passed=result.passed,
            )
            for result in run_checks(frame, year)
        ]
        years.append(YearQuality(year=year, rows=len(frame), rules=rules))
    return QualityResult(years=years)


def drift_between(dataset: Dataset, args: DriftArgs) -> DriftResult:
    results = drift.compare(dataset.year(args.before), dataset.year(args.after))
    columns = [
        ColumnDrift(
            column=result.column,
            method="psi" if result.method == "psi" else "ks",
            value=round(result.value, DIGITS),
            level=as_level(result.level),
        )
        for result in results
    ]
    drifted = [column.column for column in columns if column.level != "none"]
    return DriftResult(before=args.before, after=args.after, drifted=drifted, columns=columns)


def change_points(dataset: Dataset, args: YearsArgs) -> ChangesResult:
    frames = dataset.years(args.years)
    changes = adwin.detect_all(pd.concat(list(frames.values()), ignore_index=True))
    return ChangesResult(
        years=list(frames),
        changes=[
            ChangePoint(
                series=change.series,
                date=change.at.date().isoformat(),
                mean_before=round(change.mean_before, DIGITS),
                mean_after=round(change.mean_after, DIGITS),
            )
            for change in changes
        ],
    )


def quality_report(dataset: Dataset, args: YearsArgs) -> ReportResult:
    frames = dataset.years(args.years)
    return ReportResult(years=list(frames), markdown=report.render(report.build(frames)))


def as_level(value: drift.Level) -> Level:
    """prf-qa's drift level as the plain string the result schema allows."""
    match value:
        case drift.Level.HIGH:
            return "high"
        case drift.Level.MODERATE:
            return "moderate"
        case _:
            return "none"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[Args]
    run: Callable[[Dataset, Any], BaseModel]

    def schema(self) -> dict[str, Any]:
        """The tool as Ollama's ``tools`` parameter expects it."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _without_titles(self.args.model_json_schema()),
            },
        }


def _without_titles(schema: Any) -> Any:
    """Drop the ``title`` keys Pydantic adds: they repeat the names and cost the model tokens."""
    if isinstance(schema, dict):
        return {key: _without_titles(value) for key, value in schema.items() if key != "title"}
    if isinstance(schema, list):
        return [_without_titles(value) for value in schema]
    return schema


TOOLS = (
    Tool(
        "quality_check",
        "Run the data quality rules on the accident data of some years. Returns, for each year, "
        "how many rows break each rule (missing values, duplicates, coordinates outside Brazil, "
        "impossible km, wrong dates or weekdays, sums that do not add up).",
        YearsArgs,
        quality_check,
    ),
    Tool(
        "drift_between",
        "Measure how the accident data changed from one year to another: PSI for categorical "
        "columns and the KS statistic for numeric ones, each with a level of none, moderate or "
        "high. Use it to answer which columns or years drifted.",
        DriftArgs,
        drift_between,
    ),
    Tool(
        "change_points",
        "Find the days where the daily number of accidents, of deaths or the share of fatal "
        "accidents changed level, with ADWIN, over the given years.",
        YearsArgs,
        change_points,
    ),
    Tool(
        "quality_report",
        "Write the full Markdown report of quality rules, drift between consecutive years and "
        "change points for the given years. Long: prefer the other tools for short answers.",
        YearsArgs,
        quality_report,
    ),
)


class Registry:
    """The tools a model may call, with the dataset they read from."""

    def __init__(self, dataset: Dataset, tools: tuple[Tool, ...] = TOOLS) -> None:
        self.dataset = dataset
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool and return its result as JSON data, or ``{"error": ...}``.

        Mistakes the model can fix (an unknown tool, bad arguments, a year with no data) come
        back as an error message for the model to read, not as an exception.
        """
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name!r}; available tools: {', '.join(self.names)}"}
        try:
            args = tool.args.model_validate(arguments)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'arguments'}: {item['msg']}"
                for item in error.errors()
            )
            return {"error": f"invalid arguments for {name}: {problems}"}
        try:
            result = tool.run(self.dataset, args)
        except YearNotAvailableError as error:
            return {"error": str(error)}
        return result.model_dump(mode="json")
