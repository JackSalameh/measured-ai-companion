"""schema_check: a small JSON Schema validator for the subset of draft 2020-12 used in this volume.

Supported keywords: type (string or list), properties, required, additionalProperties (false or a schema),
enum, pattern, minLength, maxLength, minimum, maximum, items, minItems, maxItems. Anything else in a
schema raises an error, so a schema cannot silently use a keyword this checker ignores.
validate(instance, schema) returns a list of messages, one per violation, each starting with the path
(for example "$.order_id"); an empty list means the instance is valid. The tests compare the verdicts
with the jsonschema library on the chapter's cases. Standard library only.
"""
import json
import re

KNOWN = {"type", "properties", "required", "additionalProperties", "enum", "pattern", "minLength", "maxLength",
         "minimum", "maximum", "items", "minItems", "maxItems", "description", "title", "$schema"}
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is(value, t):
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[t])


def validate(inst, schema, path="$"):
    unknown = set(schema) - KNOWN
    if unknown:
        raise ValueError(f"unsupported keywords {sorted(unknown)} at {path}")
    errs = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(inst, t) for t in types):
            return [f"{path}: expected {' or '.join(types)}, got {json.dumps(inst)[:40]}"]
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: {json.dumps(inst)[:40]} is not one of {schema['enum']}")
    if isinstance(inst, str):
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            errs.append(f"{path}: {json.dumps(inst)[:40]} does not match {schema['pattern']}")
        if len(inst) < schema.get("minLength", 0) or len(inst) > schema.get("maxLength", 10 ** 9):
            errs.append(f"{path}: length {len(inst)} out of range")
    if _is(inst, "number"):
        if inst < schema.get("minimum", float("-inf")) or inst > schema.get("maximum", float("inf")):
            errs.append(f"{path}: {inst} out of range")
    if isinstance(inst, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in inst:
                errs.append(f"{path}: missing required property '{name}'")
        for name, value in inst.items():
            if name in props:
                errs += validate(value, props[name], f"{path}.{name}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: property '{name}' is not allowed")
            elif isinstance(schema.get("additionalProperties"), dict):
                errs += validate(value, schema["additionalProperties"], f"{path}.{name}")
    if isinstance(inst, list):
        if len(inst) < schema.get("minItems", 0) or len(inst) > schema.get("maxItems", 10 ** 9):
            errs.append(f"{path}: {len(inst)} items out of range")
        if "items" in schema:
            for i, v in enumerate(inst):
                errs += validate(v, schema["items"], f"{path}[{i}]")
    return errs


def parse_and_validate(text, schema):
    """Parse a model's answer as JSON (the whole answer, or the first {...} block in it) and validate it.
    Returns (object or None, list of messages)."""
    raw = text.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None, ["$: no JSON object found in the answer"]
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return None, [f"$: not valid JSON ({e.msg} at character {e.pos})"]
        return obj, ["$: text outside the JSON object"] + validate(obj, schema)
    return obj, validate(obj, schema)
