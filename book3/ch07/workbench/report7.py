"""Chapter 7 (Volume III), grounded report: prompts, slot filling and the number checker (standard library).

Two ways to let a language model write a maintenance report from computed facts:
  free   the model receives the facts and writes the whole report, numbers included;
  slots  the model may not write any number: it writes {name} wherever a value is needed, and the code
         fills each slot with the computed value.
The checker extracts every number in a report (digit strings, with their decimal points, thousands commas
and clock colons) and accepts it only if the same number appears in a fact value. It cannot tell whether
a correct number is attached to the right quantity, nor see numbers written in words."""
import json
import re

NUM = re.compile(r"\d+(?:[.,:]\d+)*")
SLOT = re.compile(r"\{([a-z_]+)\}")
SYSTEM = "You are a careful maintenance engineer writing for a plant manager."


def facts_block(facts):
    return "\n".join(f"- {k}: {v}" for k, v in facts.items())


def prompt_free(facts):
    return ("Write a short maintenance report (about 120 words) for the plant manager about the bearing below. "
            "Use only these facts and copy every number, time and date exactly as given.\n\nFACTS\n" + facts_block(facts))


def prompt_slots(facts):
    names = ", ".join("{" + k + "}" for k in facts)
    return ("Write a short maintenance report (about 120 words) for the plant manager about a monitored bearing. "
            "Do not write any number, time or date yourself. Wherever a value is needed, write its name in braces "
            "exactly as listed, for example {alarm_time}. Available names and what they mean:\n"
            + "\n".join(f"- {{{k}}}: {desc}" for k, desc in DESCRIPTIONS.items() if k in facts)
            + f"\n\nUse only these names: {names}.")


DESCRIPTIONS = {
    "machine": "the machine and bearing",
    "test_start": "when monitoring started",
    "last_record": "the last record before the rig stopped",
    "indicator": "the condition indicator monitored",
    "reference_rms_g": "the normal RMS level in g",
    "alarm_time": "when the drift detector raised its alarm",
    "alarm_rms_g": "the RMS at the alarm, in g",
    "false_alarm_design": "how often the detector is designed to give a false alarm",
    "lead_time_hours": "hours from the alarm to the last record",
    "max_rms_g": "the largest RMS, in g",
    "max_rms_time": "when the largest RMS was recorded",
    "other_bearings_alarm": "alarms on the other bearings of the shaft",
    "interval_coverage_before": "share of values inside the 80% forecast intervals before the change",
    "interval_coverage_after": "share of values inside the 80% forecast intervals after the change",
    "finding": "what was found at the end",
}


def numbers(text):
    return [t.rstrip(".,:") for t in NUM.findall(text)]


def allowed(facts):
    out = set()
    for v in facts.values():
        for t in numbers(str(v)):
            out.add(t)
            out.add(t.replace(",", ""))
    return out


def check_free(text, facts):
    ok = allowed(facts)
    bad = [t for t in numbers(text) if t not in ok and t.replace(",", "") not in ok]
    return {"numbers": len(numbers(text)), "unsupported": bad}


def fill_slots(text, facts):
    """Returns (filled text, unknown slot names, numbers the model wrote itself)."""
    unknown = sorted({m for m in SLOT.findall(text) if m not in facts})
    own = numbers(SLOT.sub(" ", text))
    filled = SLOT.sub(lambda m: str(facts.get(m.group(1), m.group(0))), text)
    return filled, unknown, own


def load_facts(path):
    return json.load(open(path, encoding="utf-8"))
