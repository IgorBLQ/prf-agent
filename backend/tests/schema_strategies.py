"""Hypothesis strategies that build values from the small JSON Schema subset the tools use.

hypothesis-jsonschema would do this for any schema, but it does not work with current Hypothesis
releases. The tool schemas only use a handful of keywords, so this covers those and refuses the
rest: a new keyword in a schema makes the contract tests fail until it is handled here.
"""

from typing import Any

from hypothesis import strategies as st

KEYWORDS = {
    "type",
    "description",
    "default",
    "enum",
    "minimum",
    "maximum",
    "items",
    "minItems",
    "maxItems",
    "properties",
    "required",
    "additionalProperties",
    "propertyNames",
    "maxProperties",
}

#: Upper bound for arrays and objects that have none, to keep examples small.
DEFAULT_MAX_SIZE = 5


def from_schema(schema: dict[str, Any]) -> st.SearchStrategy[Any]:
    """Values that the JSON schema accepts."""
    unknown = set(schema) - KEYWORDS
    if unknown:
        raise NotImplementedError(f"no strategy for the keywords {sorted(unknown)}")
    if "enum" in schema:
        return st.sampled_from(schema["enum"])
    match schema["type"]:
        case "integer":
            return st.integers(schema.get("minimum"), schema.get("maximum"))
        case "string":
            return st.text(max_size=20)
        case "boolean":
            return st.booleans()
        case "array":
            return st.lists(
                from_schema(schema["items"]),
                min_size=schema.get("minItems", 0),
                max_size=schema.get("maxItems", DEFAULT_MAX_SIZE),
            )
        case "object" if "properties" in schema:
            return _record(schema)
        case "object":
            return st.dictionaries(
                from_schema(schema["propertyNames"] | {"type": "string"}),
                from_schema(schema["additionalProperties"]),
                max_size=schema.get("maxProperties", DEFAULT_MAX_SIZE),
            )
        case other:
            raise NotImplementedError(f"no strategy for the type {other!r}")


def _record(schema: dict[str, Any]) -> st.SearchStrategy[dict[str, Any]]:
    """An object with named properties: the required ones always, the others sometimes."""
    if schema.get("additionalProperties", True) is not False:
        raise NotImplementedError("objects with properties must forbid additional ones")
    properties = {name: from_schema(prop) for name, prop in schema["properties"].items()}
    required = set(schema.get("required", []))
    return st.fixed_dictionaries(
        {name: value for name, value in properties.items() if name in required},
        optional={name: value for name, value in properties.items() if name not in required},
    )
