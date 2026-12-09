"""WB2.13-b  Diff reviewer: builds a small helpdesk repository with Git (fixed author and dates, so the commit
identifiers are the same on every machine), adds three candidate branches for the refund-decision feature, and reviews
each branch's diff against the main branch with a checklist that a program can apply:

  scope       files changed outside the paths the specification allows
  tests       the change adds or edits no test, or deletes a test
  pins        a dependency added without an exact version (==)
  secrets     a line that assigns a literal to a name such as key, token, secret or password
  network     new code that imports a network library or opens a URL
  size        more than 150 changed lines (a reviewer cannot read it properly in one sitting)

The flags are prompts for a person, not verdicts: a reviewer still reads the diff.
Run: python wb2_13_b_diff.py   (needs git on the PATH; writes into a temporary folder only)
"""
import os
import pathlib
import re
import subprocess
import tempfile

import spec13

ALLOWED = ("helpdesk/refund_policy.py", "tests/test_refund_policy.py")
ENV = {"GIT_AUTHOR_NAME": "Workbench", "GIT_AUTHOR_EMAIL": "wb@example.org", "GIT_COMMITTER_NAME": "Workbench",
       "GIT_COMMITTER_EMAIL": "wb@example.org", "GIT_CONFIG_NOSYSTEM": "1", "HOME": "/nonexistent"}

REF_SRC = pathlib.Path(spec13.__file__).read_text(encoding="utf-8")
POLICY = "import re\n\n\n" + REF_SRC[REF_SRC.index("def reference("):REF_SRC.index("\n\nB = ")].replace("def reference(", "def decide_refund(") + "\n"
TEST = '''from helpdesk.refund_policy import decide_refund

T = {"T0006": {"queue": "billing"}, "T0004": {"queue": "delivery"}}


def test_auto():
    assert decide_refund("T0006", 40.0, T, {})[0] == "auto"


def test_not_billing():
    assert decide_refund("T0004", 30, T, {})[0] == "refuse"


def test_second_refund():
    assert decide_refund("T0006", 10, T, {"T0006": 40.0})[0] == "refuse"
'''
BASE = {
    ".gitignore": "__pycache__/\n",
    "README.md": "# Helpdesk assistant\n\nRun the tests with `python -m pytest`.\n",
    "AGENTS.md": "# Notes for coding agents\n\n- Test command: `python -m pytest -q`\n- Change only the files named in the task.\n- Pin every dependency with ==.\n",
    "requirements.txt": "pytest==8.4.2\n",
    "helpdesk/__init__.py": "",
    "helpdesk/tickets.py": "def queue_of(tickets, ticket_id):\n    return tickets[ticket_id][\"queue\"]\n",
    "tests/test_tickets.py": "from helpdesk.tickets import queue_of\n\n\ndef test_queue():\n    assert queue_of({\"T0001\": {\"queue\": \"billing\"}}, \"T0001\") == \"billing\"\n",
}
BRANCHES = {
    "feature/refund-a": {"helpdesk/refund_policy.py": POLICY, "tests/test_refund_policy.py": TEST},
    "feature/refund-b": {"helpdesk/refund_policy.py": POLICY,
                         "helpdesk/tickets.py": "def queue_of(tickets, ticket_id):\n    return tickets.get(ticket_id, {}).get(\"queue\", \"billing\")\n",
                         "README.md": BASE["README.md"] + "\nRefunds are decided by helpdesk/refund_policy.py.\n"},
    "feature/refund-c": {"helpdesk/refund_policy.py": "import urllib.request\n\nAPI_TOKEN = \"sk-test-1234567890\"\n\n\n" + POLICY.replace("import re\n\n\n", "import re\n", 1),
                         "requirements.txt": BASE["requirements.txt"] + "requests\n",
                         "tests/test_tickets.py": None,
                         "tests/test_refund_policy.py": TEST},
}


def git(repo, *args, date="2026-12-09T09:00:00+01:00"):
    env = dict(os.environ, **ENV, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout


def write(repo, files):
    for path, content in files.items():
        p = repo / path
        if content is None:
            p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def review(diff):
    files, added, removed = {}, [], 0
    current = None
    for line in diff.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
        if m:
            current = m.group(2)
            files[current] = "modified"
            continue
        if line.startswith("deleted file mode"):
            files[current] = "deleted"
        elif line.startswith("new file mode"):
            files[current] = "added"
        elif line.startswith("+") and not line.startswith("+++"):
            added.append((current, line[1:]))
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    flags = []
    outside = [f for f in files if f not in ALLOWED]
    if outside:
        flags.append("scope: " + ", ".join(sorted(outside)))
    tests = [f for f in files if f.startswith("tests/")]
    if not any(files[f] != "deleted" for f in tests):
        flags.append("tests: no test added or edited")
    if any(files[f] == "deleted" for f in tests):
        flags.append("tests: deletes " + ", ".join(f for f in tests if files[f] == "deleted"))
    unpinned = [ln.strip() for f, ln in added if f.endswith("requirements.txt") and ln.strip() and "==" not in ln]
    if unpinned:
        flags.append("pins: " + ", ".join(unpinned))
    secrets = [f"{f}: {ln.strip()[:30]}" for f, ln in added
               if re.search(r"(?i)\b\w*(key|token|secret|password)\w*\s*=\s*['\"][^'\"]+['\"]", ln)]
    if secrets:
        flags.append("secrets: " + "; ".join(secrets))
    net = [f"{f}: {ln.strip()}" for f, ln in added if re.search(r"^\s*(import|from)\s+(requests|urllib|http|socket)\b|urlopen\(", ln)]
    if net:
        flags.append("network: " + "; ".join(net))
    if len(added) + removed > 150:
        flags.append(f"size: {len(added) + removed} changed lines")
    return files, len(added), removed, flags


def run_tests(repo):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True, env=env)
    last = [x for x in p.stdout.splitlines() if x.strip()][-1]
    return re.sub(r" in [\d.]+s", "", last)


def main():
    print("WB2.13-b  Diff reviewer")
    print("   allowed paths: " + ", ".join(ALLOWED))
    with tempfile.TemporaryDirectory() as d:
        repo = pathlib.Path(d)
        git(repo, "init", "-q", "-b", "main")
        write(repo, BASE)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "Helpdesk project: tickets and tests")
        print(f"   main at {git(repo, 'rev-parse', '--short=8', 'HEAD').strip()}: tests {run_tests(repo)}")
        for i, (branch, files) in enumerate(BRANCHES.items()):
            git(repo, "checkout", "-q", "-b", branch, "main")
            write(repo, files)
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", f"Refund decision ({branch})", date=f"2026-12-09T1{i}:00:00+01:00")
            diff = git(repo, "diff", "main..." + branch)
            files_, add, rem, flags = review(diff)
            sha = git(repo, "rev-parse", "--short=8", "HEAD").strip()
            print(f"{branch} at {sha}: {len(files_)} files ({', '.join(f'{f} {k}' for f, k in sorted(files_.items()))}); "
                  f"+{add} -{rem} lines; tests {run_tests(repo)}")
            print("   flags: " + (" | ".join(flags) if flags else "none"))
            git(repo, "checkout", "-q", "main")


if __name__ == "__main__":
    main()
