"""A text demo of the EMI reminder agent, with the classifier as its router.

LangGraph runs the conversation as a graph: the borrower's reply goes to the
classify node, a conditional edge picks the next step from the label, and an
in-memory checkpointer keeps the state between turns, so "ask again" counts
attempts across replies on the same call.

    python src/agent_demo.py "salary aate hi bhar dunga"
    python src/agent_demo.py --chat                     # type replies, one turn at a time
    python src/agent_demo.py --model model "already kattiten sir"   # use a trained model folder

By default the router is the TF-IDF baseline, trained from data/train.jsonl in a
second, so the demo runs without a GPU or a downloaded model.
"""
import argparse
import operator
import uuid
from typing import Annotated, Callable, List, Optional, Tuple, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from build_dataset import ROOT

Classifier = Callable[[str], Tuple[str, float]]

MIN_CONFIDENCE = 0.6
MAX_ATTEMPTS = 2

# For each label: the graph node, the outcome it records, and what the agent says.
# Hardship, refusals and disputes go to a person: an agent should not negotiate
# or argue about money on its own.
ACTIONS = {
    "promise_to_pay": ("confirm_date", "promise_noted", "Thank you. Which date should I note for the payment?"),
    "already_paid": ("ask_reference", "check_payment", "Thanks for paying. Could you share the UTR or receipt number so we can match it?"),
    "financial_hardship": ("hand_over_hardship", "hand_over", "I understand. I'll connect you to a colleague who can discuss your options."),
    "refuses_to_pay": ("hand_over_refusal", "hand_over", "I've noted that. A colleague from the loan team will contact you."),
    "dispute": ("hand_over_dispute", "hand_over", "Sorry about that. I'm raising this with the loan team; they'll check the amount and call you."),
    "wrong_person": ("close_wrong_person", "wrong_person", "Sorry to disturb you. We'll update our records."),
    "call_back_later": ("schedule_callback", "call_back", "No problem. When would be a good time to call back?"),
    "asks_for_details": ("share_details", "details_sent", "Your EMI details and the payment link are being sent to you by SMS now."),
}
ASK_AGAIN = ("ask_again", "waiting_for_reply", "Sorry, I didn't catch that. Will you be able to pay this month's EMI?")
GIVE_UP = ("hand_over_unclear", "hand_over", "Sorry for the trouble. A colleague will call you back.")


class CallState(TypedDict, total=False):
    reply: str
    intent: str
    confidence: float
    attempts: int  # unclear replies in a row on this call
    agent_says: str
    outcome: str
    transcript: Annotated[List[str], operator.add]


def build_agent(classify: Classifier, min_confidence: float = MIN_CONFIDENCE):
    def classify_node(state: CallState) -> CallState:
        label, conf = classify(state["reply"])
        intent = label if conf >= min_confidence else "unclear"
        attempts = state.get("attempts", 0) + 1 if intent == "unclear" else 0
        return {"intent": intent, "confidence": round(conf, 3), "attempts": attempts,
                "transcript": [f"borrower: {state['reply']}", f"classifier: {intent} ({conf:.2f})"]}

    def route(state: CallState) -> str:
        if state["intent"] == "unclear":
            return ASK_AGAIN[0] if state["attempts"] < MAX_ATTEMPTS else GIVE_UP[0]
        return ACTIONS[state["intent"]][0]

    def say(outcome: str, text: str):
        def node(state: CallState) -> CallState:
            return {"agent_says": text, "outcome": outcome, "transcript": [f"agent: {text}"]}
        return node

    steps = [ASK_AGAIN, GIVE_UP, *ACTIONS.values()]
    graph = StateGraph(CallState)
    graph.add_node("classify", classify_node)
    for node, outcome, text in steps:
        graph.add_node(node, say(outcome, text))
        graph.add_edge(node, END)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route, [node for node, _, _ in steps])
    return graph.compile(checkpointer=InMemorySaver())


def tfidf_classifier() -> Classifier:
    from baseline import make_model
    from evaluate import load_jsonl
    rows = load_jsonl(ROOT / "data" / "train.jsonl")
    model = make_model().fit([r["text"] for r in rows], [r["label"] for r in rows])

    def classify(text: str) -> Tuple[str, float]:
        probs = model.predict_proba([text])[0]
        best = probs.argmax()
        return str(model.classes_[best]), float(probs[best])
    return classify


def trained_classifier(folder: str) -> Classifier:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).eval()

    def classify(text: str) -> Tuple[str, float]:
        with torch.no_grad():
            probs = model(**tokenizer([text], return_tensors="pt", truncation=True, max_length=64)).logits.softmax(-1)[0]
        conf, idx = probs.max(0)
        return model.config.id2label[int(idx)], float(conf)
    return classify


def turn(agent, thread: str, reply: str) -> CallState:
    return agent.invoke({"reply": reply}, config={"configurable": {"thread_id": thread}})


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="trained model folder (default: TF-IDF baseline)")
    parser.add_argument("--chat", action="store_true", help="type several replies in one call")
    parser.add_argument("replies", nargs="*")
    args = parser.parse_args(argv)

    classify = trained_classifier(args.model) if args.model else tfidf_classifier()
    agent = build_agent(classify)
    replies = args.replies or (["salary aate hi bhar dunga"] if not args.chat else [])
    for reply in replies:
        state = turn(agent, str(uuid.uuid4()), reply)  # each reply is its own call
        print(f"{reply!r} -> {state['intent']} ({state['confidence']}) -> {state['outcome']}: {state['agent_says']}")
    thread = str(uuid.uuid4())
    while args.chat:
        reply = input("borrower> ").strip()
        if not reply:
            break
        state = turn(agent, thread, reply)
        print(f"  [{state['intent']} {state['confidence']}] agent: {state['agent_says']}")
        if state["outcome"] != "waiting_for_reply":
            break


if __name__ == "__main__":
    main()
