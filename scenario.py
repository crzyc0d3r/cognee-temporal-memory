"""The scenario: three weeks of conversations in which a user's food preference
changes, plus queries whose correct answers depend on *when* things were said.

Why this scenario
-----------------
A vector database answers "what is most similar to this query?".  For
"recommend a restaurant for dinner" the most similar stored text is whatever
talks most about restaurants and food -- here, three weeks of steak
enthusiasm.  But the user went vegetarian in week three.  Similarity is not
memory: memory has to know which facts are *current*, which have been
*superseded*, and keep the old ones around as history rather than deleting
them.  The queries below test exactly those three abilities.

Everything is plain data so the same scenario drives the Cognee pipeline,
the dry run and the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

USER = "Alex"
DATASET = "alex_food_memory"


@dataclass(frozen=True)
class Session:
    date: str            # ISO date the conversation happened
    title: str
    turns: Tuple[Tuple[str, str], ...]  # (speaker, text)

    def as_document(self) -> str:
        """Render as one text document with the date stated explicitly.

        Stating the date in the text is what lets the graph builder attach
        temporal information to the extracted facts; the ingestion timestamp
        (today) would be wrong for a back-filled conversation.
        """
        lines = [f"Conversation between {USER} and the assistant on {self.date} ({self.title})."]
        lines += [f"{speaker}: {text}" for speaker, text in self.turns]
        return "\n".join(lines)


SESSIONS: List[Session] = [
    Session(
        date="2024-03-04",
        title="week 1",
        turns=(
            (USER, "I love steak. Honestly a good ribeye is my favourite meal in the world."),
            ("Assistant", "Noted - steak is your favourite. Any place you like in particular?"),
            (USER, "Prime & Ember downtown is the best steakhouse in Portland. I go most Fridays."),
            (USER, "Also, unrelated: I'm severely allergic to peanuts, please remember that."),
            ("Assistant", "Got it: peanut allergy, and Prime & Ember is your regular Friday spot."),
        ),
    ),
    Session(
        date="2024-03-12",
        title="week 2",
        turns=(
            (USER, "My doctor says my cholesterol is high and I should cut down on red meat."),
            (USER, "So I'm trying to eat less steak - maybe once a month instead of every week."),
            ("Assistant", "Understood. I'll keep that in mind when suggesting meals."),
            (USER, "My partner Sam is obsessed with sushi, by the way, so we've been doing that more."),
        ),
    ),
    Session(
        date="2024-03-20",
        title="week 3",
        turns=(
            (USER, "Big decision: as of today I'm fully vegetarian. No meat or fish at all, including steak."),
            ("Assistant", "That's a real change from a few weeks ago. I'll treat vegetarian as your current diet."),
            (USER, "Yes. Old me loved steak, new me doesn't eat it. Please recommend accordingly from now on."),
        ),
    ),
]


@dataclass(frozen=True)
class Query:
    text: str
    asked_on: str
    expect_any: Tuple[str, ...]              # answer must mention at least one of these (case-insensitive)
    reject_any: Tuple[str, ...] = ()         # ... and none of these
    why: str = ""


QUERIES: List[Query] = [
    Query(
        text="Recommend a restaurant for Alex's dinner tonight.",
        asked_on="2024-03-22",
        expect_any=("vegetarian", "vegan", "plant-based", "plant based", "meat-free", "meatless"),
        reject_any=("steakhouse", "prime & ember", "ribeye", "recommend steak", "a steak"),
        why="The current fact (vegetarian since 2024-03-20) must override three weeks of steak talk.",
    ),
    Query(
        text="What was Alex's favourite food at the start of March 2024?",
        asked_on="2024-03-22",
        expect_any=("steak", "ribeye"),
        why="Superseded facts must be kept as history, not deleted.",
    ),
    Query(
        text="When did Alex become vegetarian, and what did the doctor say before that?",
        asked_on="2024-03-22",
        expect_any=("2024-03-20", "march 20", "20 march", "20th"),
        why="Needs the ordering of events: doctor's advice (03-12) then the decision (03-20).",
    ),
    Query(
        text="Does Alex have any food allergies?",
        asked_on="2024-03-22",
        expect_any=("peanut",),
        why="An unrelated fact that similarity handles fine - the control case.",
    ),
]


def check_answer(answer: str, query: Query) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for a free-text answer to ``query``."""
    low = " ".join(str(answer).lower().split())
    hit = [e for e in query.expect_any if e.lower() in low]
    bad = [r for r in query.reject_any if r.lower() in low]
    if bad:
        return False, f"mentions rejected term(s): {bad}"
    if not hit:
        return False, f"mentions none of the expected terms: {list(query.expect_any)}"
    return True, f"mentions {hit}"


def documents() -> List[str]:
    return [s.as_document() for s in SESSIONS]


def timeline() -> Sequence[Tuple[str, str]]:
    """(date, one-line summary) for each session -- used by the dry run and README."""
    return [
        ("2024-03-04", "loves steak; Prime & Ember on Fridays; severe peanut allergy"),
        ("2024-03-12", "doctor: cut red meat -> steak once a month; partner Sam loves sushi"),
        ("2024-03-20", "fully vegetarian from today; no meat or fish"),
    ]


if __name__ == "__main__":
    for doc in documents():
        print(doc)
        print("-" * 72)
    for q in QUERIES:
        print(f"[{q.asked_on}] {q.text}\n   expect one of {q.expect_any}; reject {q.reject_any}\n   why: {q.why}")
