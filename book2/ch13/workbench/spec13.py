"""The specification of the chapter 13 feature (refund decision for the helpdesk assistant), the two prompts sent to
the local model, the reference implementation and the acceptance tests. Standard library only (runs on the author's PC).
"""
import re

SPEC = """decide_refund(ticket_id, amount, tickets, refunded) -> (decision, reason)
tickets: dict mapping a ticket identifier to a dict with at least the key "queue".
refunded: dict mapping a ticket identifier to the amount already refunded on it.
decision is one of "auto", "person", "refuse"; reason is a short text. Apply the rules in this order:
1. ticket_id must be "T" followed by exactly four digits and must be a key of tickets; otherwise ("refuse", "unknown ticket").
2. The ticket's queue must be "billing"; otherwise ("refuse", "not a billing ticket").
3. amount may be an int, a float, or a string such as "40" or "40.5" or "40.50"; it must be greater than 0 and have at most
   two decimals; otherwise ("refuse", "invalid amount").
4. If ticket_id is already a key of refunded: ("refuse", "already refunded").
5. If amount <= 50: ("auto", "within the automatic limit"); if amount <= 200: ("person", "needs approval");
   otherwise ("refuse", "above the limit")."""

PROMPT_VAGUE = ("Write a Python function decide_refund(ticket_id, amount, tickets, refunded) for a helpdesk. It decides "
                "whether a refund can be issued automatically, needs a person, or must be refused, and returns a tuple "
                "(decision, reason) with decision \"auto\", \"person\" or \"refuse\". Reply with the Python code only.")
PROMPT_SPEC = ("Write the Python function specified below. Follow every rule exactly and in order. Use only the standard "
               "library. Reply with the Python code only.\n\n" + SPEC + "\n\nExamples:\n"
               "decide_refund(\"T0006\", 40.0, {\"T0006\": {\"queue\": \"billing\"}}, {}) == (\"auto\", \"within the automatic limit\")\n"
               "decide_refund(\"T0004\", 30, {\"T0004\": {\"queue\": \"delivery\"}}, {}) == (\"refuse\", \"not a billing ticket\")\n"
               "decide_refund(\"T0014\", \"120.00\", {\"T0014\": {\"queue\": \"billing\"}}, {}) == (\"person\", \"needs approval\")")


def reference(ticket_id, amount, tickets, refunded):
    """The author's implementation of SPEC; the acceptance tests are checked against it first."""
    if not isinstance(ticket_id, str) or not re.fullmatch(r"T[0-9]{4}", ticket_id) or ticket_id not in tickets:
        return ("refuse", "unknown ticket")
    if tickets[ticket_id].get("queue") != "billing":
        return ("refuse", "not a billing ticket")
    if isinstance(amount, bool):
        return ("refuse", "invalid amount")
    if isinstance(amount, str):
        if not re.fullmatch(r"[0-9]+(\.[0-9]{1,2})?", amount):
            return ("refuse", "invalid amount")
        value = float(amount)
    elif isinstance(amount, (int, float)):
        value = float(amount)
        if round(value, 2) != value:
            return ("refuse", "invalid amount")
    else:
        return ("refuse", "invalid amount")
    if not value > 0:
        return ("refuse", "invalid amount")
    if ticket_id in refunded:
        return ("refuse", "already refunded")
    if value <= 50:
        return ("auto", "within the automatic limit")
    if value <= 200:
        return ("person", "needs approval")
    return ("refuse", "above the limit")


B = {"queue": "billing"}
TICKETS = {"T0006": B, "T0010": B, "T0014": B, "T0022": B, "T0004": {"queue": "delivery"}}
# (name, call arguments, expected decision): the acceptance tests check the decision; the reason is not tested
TESTS = [
    ("auto, float amount", ("T0006", 40.0, TICKETS, {}), "auto"),
    ("auto, integer amount", ("T0010", 25, TICKETS, {}), "auto"),
    ("auto at the limit", ("T0010", 50, TICKETS, {}), "auto"),
    ("person just above 50", ("T0014", 50.01, TICKETS, {}), "person"),
    ("person, string amount", ("T0014", "120.00", TICKETS, {}), "person"),
    ("person at 200", ("T0014", 200, TICKETS, {}), "person"),
    ("refuse above 200", ("T0014", 480, TICKETS, {}), "refuse"),
    ("refuse, not billing", ("T0004", 30, TICKETS, {}), "refuse"),
    ("refuse, unknown ticket", ("T9417", 30, TICKETS, {}), "refuse"),
    ("refuse, malformed identifier", ("T42", 30, TICKETS, {}), "refuse"),
    ("refuse, zero amount", ("T0006", 0, TICKETS, {}), "refuse"),
    ("refuse, negative amount", ("T0006", -5, TICKETS, {}), "refuse"),
    ("refuse, three decimals", ("T0006", "10.005", TICKETS, {}), "refuse"),
    ("refuse, text amount", ("T0006", "forty", TICKETS, {}), "refuse"),
    ("refuse, second refund", ("T0022", 50, TICKETS, {"T0022": 50.0}), "refuse"),
    ("rule order: unknown before amount", ("T9999", "abc", TICKETS, {}), "refuse"),
]


def check_reference():
    for name, args, want in TESTS:
        assert reference(*args)[0] == want, name
    return len(TESTS)


if __name__ == "__main__":
    print(f"spec13: reference passes all {check_reference()} acceptance tests")
