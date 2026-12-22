import pytest

pytest.importorskip("langgraph")

from agent_demo import ACTIONS, MAX_ATTEMPTS, build_agent, turn  # noqa: E402


def fixed(answers):
    """A stand-in classifier: reply text -> (label, confidence)."""
    return lambda text: answers[text]


def test_each_label_reaches_its_action():
    answers = {label: (label, 0.95) for label in ACTIONS}
    agent = build_agent(fixed(answers))
    for label, (node, outcome, text) in ACTIONS.items():
        state = turn(agent, f"thread-{label}", label)
        assert state["outcome"] == outcome and state["agent_says"] == text


def test_unclear_asks_again_then_hands_over_on_the_same_call():
    agent = build_agent(fixed({"hmm": ("promise_to_pay", 0.3)}))
    first = turn(agent, "call-1", "hmm")
    assert first["intent"] == "unclear" and first["outcome"] == "waiting_for_reply"
    second = turn(agent, "call-1", "hmm")
    assert second["attempts"] == MAX_ATTEMPTS and second["outcome"] == "hand_over"
    assert len(second["transcript"]) == 6  # kept across turns by the checkpointer


def test_a_new_call_starts_fresh():
    agent = build_agent(fixed({"hmm": ("promise_to_pay", 0.3)}))
    turn(agent, "call-a", "hmm")
    assert turn(agent, "call-b", "hmm")["attempts"] == 1


def test_demo_runs_with_the_tfidf_router(capsys):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "src/build_dataset.py"], cwd=root, check=True)
    out = subprocess.run([sys.executable, "src/agent_demo.py", "wrong number, I am not Rahul"],
                         cwd=root, check=True, capture_output=True, text=True).stdout
    assert "wrong_person" in out


def test_a_clear_reply_resets_the_unclear_count():
    agent = build_agent(fixed({"hmm": ("promise_to_pay", 0.3), "busy": ("call_back_later", 0.9)}))
    turn(agent, "call-c", "hmm")
    turn(agent, "call-c", "busy")
    assert turn(agent, "call-c", "hmm")["outcome"] == "waiting_for_reply"
