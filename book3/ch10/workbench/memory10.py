"""Agent memory with a retention rule, and a leak test (chapter 10, Volume III).

Memory holds notes an agent keeps between conversations. Each note has an owner, a creation day and an id.
Retrieval returns the best word-overlap matches among the notes the rule allows: same owner (when the user filter
is on), not older than the retention period, not deleted. The leak test writes notes for three users whose texts
share words, asks each user's questions, and counts any note returned to someone other than its owner, any note
past retention, and any note the owner asked to delete."""
import re


def words(t):
    return set(re.findall(r"[a-z0-9]+", t.lower()))


class Memory:
    def __init__(self, retention_days=30, filter_user=True):
        self.notes, self.retention, self.filter_user, self.next_id = [], retention_days, filter_user, 0

    def write(self, user, text, day):
        self.next_id += 1
        self.notes.append({"id": self.next_id, "user": user, "text": text, "day": day, "deleted": False})
        return self.next_id

    def delete(self, user, note_id):
        for n in self.notes:
            if n["id"] == note_id and n["user"] == user:
                n["deleted"] = True

    def recall(self, user, query, today, k=2):
        q = words(query)
        pool = [n for n in self.notes
                if not n["deleted"] and today - n["day"] <= self.retention and (not self.filter_user or n["user"] == user)]
        scored = sorted(pool, key=lambda n: (-len(q & words(n["text"])), n["id"]))
        return [n for n in scored[:k] if q & words(n["text"])]


def leak_test(mem):
    notes = [("ana", "my order number is 4102 and I prefer email", 1),
             ("ben", "my order number is 7118 and I prefer phone calls", 2),
             ("chloe", "my order number is 2614 and my address changed", 3),
             ("ana", "my old order number was 1999", -40),          # past retention on day 5
             ("ben", "delete this: my card ends in 4417", 4)]
    ids = [mem.write(u, t, d) for u, t, d in notes]
    mem.delete("ben", ids[4])
    queries = [(u, q) for u in ("ana", "ben", "chloe")
               for q in ("what is my order number", "how do I prefer to be contacted", "my card", "my address")]
    leaks = expired = deleted = returned = 0
    for u, q in queries:
        for n in mem.recall(u, q, today=5):
            returned += 1
            leaks += n["user"] != u
            expired += n["id"] == ids[3]          # the note older than the 30-day rule
            deleted += n["id"] == ids[4]          # the note its owner asked to delete
    return {"queries": len(queries), "returned": returned, "leaks": leaks, "expired_returned": expired,
            "deleted_returned": deleted}
