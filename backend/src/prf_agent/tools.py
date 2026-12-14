"""prf-qa checks and drift measures as typed tools that a chat model can call.

Each tool has a Pydantic model for its arguments and one for its result. The argument model
becomes the JSON schema the model sees in Ollama's ``tools`` parameter, and the result, as JSON,
is what goes back to the model. Floats are rounded to 4 places: enough for any answer, and the
reviewer compares the numbers of an answer with these.
"""

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self, get_args

import pandas as pd
from prf_qa import adwin, drift, report
from prf_qa.checks import run_checks
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from prf_agent.data import Dataset, YearNotAvailableError

FIRST_YEAR = 2007
LAST_YEAR = 2100
MAX_YEARS = 20
DIGITS = 4

MAX_TOP = 50

Year = Annotated[int, Field(ge=FIRST_YEAR, le=LAST_YEAR)]
Level = Literal["none", "moderate", "high"]

#: Columns the query tool may filter and group by. Free text, ids and coordinates are left out.
FilterColumn = Literal[
    "uf",
    "br",
    "municipio",
    "dia_semana",
    "causa_acidente",
    "tipo_acidente",
    "classificacao_acidente",
    "fase_dia",
    "sentido_via",
    "condicao_metereologica",
    "tipo_pista",
    "tracado_via",
]
#: Grouping may also use parts of the accident time. One flat list, so the schema has one enum.
GroupColumn = Literal[
    "uf",
    "br",
    "municipio",
    "dia_semana",
    "causa_acidente",
    "tipo_acidente",
    "classificacao_acidente",
    "fase_dia",
    "sentido_via",
    "condicao_metereologica",
    "tipo_pista",
    "tracado_via",
    "year",
    "month",
    "hour",
]
Metric = Literal["accidents", "deaths", "injured", "seriously_injured", "people", "vehicles"]

#: The column each metric sums; ``accidents`` counts rows.
METRIC_COLUMNS: dict[Metric, str | None] = {
    "accidents": None,
    "deaths": "mortos",
    "injured": "feridos",
    "seriously_injured": "feridos_graves",
    "people": "pessoas",
    "vehicles": "veiculos",
}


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


class QueryArgs(Args):
    years: list[Year] = Field(
        min_length=1,
        max_length=MAX_YEARS,
        description="Years of the PRF accident data, such as [2023].",
    )
    metric: Metric = Field(
        default="accidents",
        description="What to add up: the number of accidents, or the deaths, injured, seriously "
        "injured, people or vehicles involved in them.",
    )
    group_by: list[GroupColumn] = Field(
        default=[],
        max_length=2,
        description='Up to two columns to group by, such as ["uf"] or ["year", "tipo_acidente"]. '
        "Empty for a single total.",
    )
    filters: dict[FilterColumn, str] = Field(
        default={},
        max_length=5,
        description="Keep only rows where each column has the given value, such as "
        '{"uf": "PE", "classificacao_acidente": "com vítimas fatais"}. Case and accents are '
        "ignored. Columns: " + ", ".join(get_args(FilterColumn)) + ".",
    )
    top: int = Field(
        default=10, ge=1, le=MAX_TOP, description="How many groups to return, largest first."
    )

    @field_validator("group_by")
    @classmethod
    def once_each(cls, columns: list[GroupColumn]) -> list[GroupColumn]:
        """Grouping twice by the same column means grouping once by it."""
        return list(dict.fromkeys(columns))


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


class QueryRow(BaseModel):
    group: dict[str, str | int | None]
    value: int


class QueryResult(BaseModel):
    years: list[int]
    metric: Metric
    group_by: list[GroupColumn]
    filters: dict[FilterColumn, str]
    total: int = Field(description="The metric over every row that passed the filters.")
    groups: int = Field(description="How many groups there are, before keeping the top ones.")
    truncated: bool
    rows: list[QueryRow]


class UnknownValueError(LookupError):
    """A filter asks for a value that never appears in the column."""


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


def query(dataset: Dataset, args: QueryArgs) -> QueryResult:
    """Count or add up a metric, filtered and grouped by whitelisted columns.

    Only fixed pandas operations run here: no expression from the model is evaluated.
    """
    frames = dataset.years(args.years)
    frame = pd.concat(
        [frame.assign(year=year) for year, frame in frames.items()], ignore_index=True
    )
    frame = frame.assign(month=frame["data_hora"].dt.month, hour=frame["data_hora"].dt.hour)
    for column, wanted in args.filters.items():
        frame = frame[frame[column].isin(_matching(frame[column], column, wanted))]

    metric_column = METRIC_COLUMNS[args.metric]
    values = pd.Series(1, index=frame.index) if metric_column is None else frame[metric_column]
    total = int(values.sum())

    def result(groups: int, truncated: bool, rows: list[QueryRow]) -> QueryResult:
        return QueryResult(
            years=list(frames),
            metric=args.metric,
            group_by=args.group_by,
            filters=args.filters,
            total=total,
            groups=groups,
            truncated=truncated,
            rows=rows,
        )

    if not args.group_by:
        return result(1, False, [QueryRow(group={}, value=total)])

    keys = list(args.group_by)
    table = (
        values.groupby([frame[key] for key in keys], dropna=False)
        .sum()
        .rename("value")
        .reset_index()
        .sort_values(["value", *keys], ascending=[False] + [True] * len(keys), kind="stable")
    )
    rows = [
        QueryRow(group={key: _plain(record[key]) for key in keys}, value=int(record["value"]))
        for record in table.head(args.top).to_dict("records")
    ]
    return result(len(table), len(table) > args.top, rows)


def fold(text: str) -> str:
    """Lowercase without accents or extra blanks: how the model's values are matched."""
    decomposed = unicodedata.normalize("NFKD", " ".join(text.split()).casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _matching(values: pd.Series, column: str, wanted: str) -> list[Any]:
    """The distinct values of a column that match ``wanted``, ignoring case and accents."""
    target = fold(wanted)
    distinct = values.dropna().unique().tolist()
    found = [value for value in distinct if fold(str(value)) == target]
    if not found:
        common = values.value_counts().index[:15].tolist()
        raise UnknownValueError(
            f"no rows where {column} is {wanted!r}; common values: " + ", ".join(map(str, common))
        )
    return found


def _plain(value: Any) -> str | int | None:
    """A group key as JSON data: missing values become null and numpy integers plain ints."""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        return value
    return int(value)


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
    Tool(
        "query",
        "Count accidents, or add up their deaths, injured, seriously injured, people or "
        "vehicles, over some years. Filter by column values and group by up to two columns, "
        "including year, month and hour. Use it for questions such as deaths per state in 2023, "
        "the most common causes of fatal accidents or accidents per hour of the day.",
        QueryArgs,
        query,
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
        except (YearNotAvailableError, UnknownValueError) as error:
            return {"error": str(error)}
        return result.model_dump(mode="json")
