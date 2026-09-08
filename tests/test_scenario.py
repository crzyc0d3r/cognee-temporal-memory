import subprocess
import sys
from pathlib import Path

import inspect_graph
from memory_demo import render_result
from scenario import DATASET, QUERIES, SESSIONS, check_answer, documents, timeline

ROOT = Path(__file__).resolve().parent.parent


def test_sessions_are_dated_and_ordered():
    dates = [s.date for s in SESSIONS]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    for s, doc in zip(SESSIONS, documents()):
        assert s.date in doc.splitlines()[0]  # the date is stated in the text itself
        assert all(text in doc for _, text in s.turns)
    assert len(timeline()) == len(SESSIONS)


def test_scenario_tells_the_preference_change_story():
    docs = " ".join(documents()).lower()
    assert "steak" in docs and "vegetarian" in docs and "peanut" in docs
    # the change happens in the last session, the enthusiasm in the first
    assert "vegetarian" in documents()[-1].lower() and "vegetarian" not in documents()[0].lower()


def test_check_answer_rejects_similarity_style_mistakes():
    dinner = QUERIES[0]
    ok, _ = check_answer("Alex is vegetarian now, so try a plant-based place like Harvest Table.", dinner)
    assert ok
    ok, reason = check_answer("Alex loves steak - Prime & Ember steakhouse on Friday!", dinner)
    assert not ok and "rejected" in reason
    ok, reason = check_answer("Try the new Italian place downtown.", dinner)
    assert not ok and "none of the expected" in reason

    history = QUERIES[1]
    assert check_answer("At the start of March Alex's favourite food was steak.", history)[0]
    when = QUERIES[2]
    assert check_answer("Alex became vegetarian on 2024-03-20 after the doctor advised cutting red meat.", when)[0]
    assert check_answer("Alex has a severe peanut allergy.", QUERIES[3])[0]


def test_render_result_handles_cognee_shapes():
    assert render_result("plain answer") == "plain answer"
    assert render_result(["a", "b"]) == "a\n      b"
    assert render_result([{"text": "chunk one"}, {"text": "chunk two"}], limit=1) == "chunk one"
    assert render_result(None) == "(no result)"
    assert "x" in render_result({"other": "x"})


def test_inspect_graph_printing(capsys):
    import re

    nodes = [("n1", {"name": "Alex", "type": "Person"}),
             ("n2", {"name": "steak", "type": "Food", "valid_to": "2024-03-20"}),
             ("n3", {"name": "Lisbon", "type": "City"})]
    edges = [("n1", "n2", "loved", {"valid_from": "2024-03-04"}), ("n1", "n3", "visited", {})]
    inspect_graph.print_graph(nodes, edges, re.compile(r"steak|alex", re.I), show_all=False)
    out = capsys.readouterr().out
    assert "Alex" in out and "steak" in out and "valid_to=2024-03-20" in out and "--loved-->" in out
    assert "Lisbon" not in out.split("EDGES")[0]  # filtered out of the node list


def test_dry_run_needs_no_cognee():
    proc = subprocess.run([sys.executable, "memory_demo.py", "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert DATASET in proc.stdout and "cognee.cognify" in proc.stdout and "vegetarian" in proc.stdout
