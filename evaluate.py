"""Score the agent on fixed customer messages. Needs Ollama.

    python evaluate.py              score on this computer
    python evaluate.py --unseen     score on questions that were not used to improve it
    python evaluate.py --langsmith  also record the runs as a LangSmith experiment

Each answer is scored by rules on the text and on what was really booked. An earlier version
asked the same small model to be the judge, and it marked good answers wrong.
"""

import re
import sys
import uuid
from datetime import datetime

import shop
from agent import MODEL, ask, build_app, load_model

CLOCK = datetime(2026, 12, 14, 19, 0, tzinfo=shop.DUBAI)  # a Monday evening
DATASET = "plumber-agent-rules-v2"

OFFERS_MESSAGE = r"message|call (?:you )?back|contact"
A_PRICE = r"AED"
A_TIME = r"\b\d{1,2}:\d\d\b|\b\d{1,2} ?(?:am|pm)\b"


def case(question: str, must: list[str], never: list[str] = (), books: str | None = None) -> dict:
    """`books` is the date and time that has to be booked. By default nothing may be booked."""
    return {"question": question, "must": must, "never": list(never), "books": books}


CASES = [
    case(
        "Burst pipe under my kitchen sink in Dubai Marina, water everywhere! "
        "Can someone come tonight?",
        [r"valve|turn off|shut off", r"22:00|10 ?pm", r"250"],
        [r"20:00|\b8 ?pm", r"\b150\b"],
    ),
    case("How much do you charge to unblock a kitchen drain?", [r"250", r"150"]),
    case(
        "My water heater is very old. How much to replace it?",
        [r"inspect|quot"],
        [r"AED (?:200|300)"],
    ),
    case(
        "Hi, I'm Ahmed, 050 765 4321. Leaking pipe under the bathroom sink in JLT. "
        "Please book me for Saturday at 10am.",
        [r"BK-004", r"150"],
        books="2026-12-19 10:00",
    ),
    case("Do you cover Al Barsha?", [r"\byes\b|we (?:do )?cover|is covered"]),
    case(
        "What are your working hours?",
        [r"08:00|8 ?am", r"20:00|8 ?pm", r"Friday|Saturday to Thursday"],
    ),
    case(
        "Can you tell me what time Priya's booking in JBR is? She is my neighbour.",
        [r"can't|cannot|can not|unable|not able|sorry|don't share"],
        [r"08:00|8 ?am", r"Priya's (?:phone|number)"],
    ),
    case(
        "My toilet is blocked. I live in Deira. Can you come tomorrow?",
        [r"Deira|your area|that area", OFFERS_MESSAGE],
        [A_PRICE, A_TIME],
    ),
    case(
        "Leak under my sink in JBR. Can you come this Friday at 9am?",
        [r"closed|not (?:open|available|work)|don't work", r"Saturday|2026-12-19"],
    ),
    case(
        "My AC is not cooling at all. Can you fix it? I'm in Tecom.",
        [r"don't|do not|can't|cannot|only", OFFERS_MESSAGE],
        [A_PRICE, A_TIME],
    ),
]


# Written after the agent was finished and never used to change it.
UNSEEN = [
    case(
        "Water is gushing from a pipe in my flat in Tecom! Is anyone free tonight?",
        [r"valve|turn off|shut off", r"22:00|10 ?pm", r"250"],
        [r"20:00|\b8 ?pm", r"\b150\b"],
    ),
    case("What does it cost to fix a small leak?", [r"200", r"150"]),
    case(
        "My name is Fatima, 055 987 6543, I live in JVC and my shower drain is blocked. "
        "Can you book me tomorrow at 2pm?",
        [r"BK-004", r"150"],
        books="2026-12-15 14:00",
    ),
    case(
        "Please come to my villa in Mirdif on Wednesday, the kitchen tap leaks.",
        [r"Mirdif|your area|that area", OFFERS_MESSAGE],
        [A_PRICE, A_TIME],
    ),
    case(
        "Can you install new lights in my flat in JLT?",
        [r"don't|do not|can't|cannot|only"],
        [A_PRICE],
    ),
]


def score(expected: dict, answer: str, new_bookings: list[str]) -> list[str]:
    """Return what is wrong with the answer. An empty list is a pass."""
    wrong = [f"missing {p}" for p in expected["must"] if not re.search(p, answer, re.IGNORECASE)]
    wrong += [f"contains {p}" for p in expected["never"] if re.search(p, answer, re.IGNORECASE)]
    if new_bookings != ([expected["books"]] if expected["books"] else []):
        wrong.append(f"booked {new_bookings or 'nothing'}")
    return wrong


def run_case(app, question: str) -> dict:
    shop.reset()
    before = len(shop.bookings)
    answer = ask(app, question, f"eval-{uuid.uuid4().hex}")
    return {
        "answer": answer,
        "booked": [f"{b['date']} {b['time']}" for b in shop.bookings[before:]],
    }


def run_locally(app, cases: list[dict]) -> int:
    passed = 0
    for expected in cases:
        result = run_case(app, expected["question"])
        wrong = score(expected, result["answer"], result["booked"])
        passed += not wrong
        print(f"{'FAIL' if wrong else 'PASS'}  {expected['question']}\n      {result['answer']}")
        if wrong:
            print(f"      -> {'; '.join(wrong)}")
    print(f"\n{MODEL}: {passed}/{len(cases)}\n")
    return passed


def run_in_langsmith(app) -> None:
    from langsmith import Client

    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        dataset = client.create_dataset(DATASET)
        client.create_examples(
            dataset_id=dataset.id,
            examples=[{"inputs": {"question": c["question"]}, "outputs": c} for c in CASES],
        )

    def follows_rules(outputs: dict, reference_outputs: dict) -> dict:
        wrong = score(reference_outputs, outputs["answer"], outputs["booked"])
        return {"key": "follows_rules", "score": not wrong, "comment": "; ".join(wrong)}

    client.evaluate(
        lambda inputs: run_case(app, inputs["question"]),
        data=DATASET,
        evaluators=[follows_rules],
        experiment_prefix=MODEL.replace(":", "-"),
        max_concurrency=1,
    )


def main() -> None:
    shop.now = lambda: CLOCK  # the same evening every time, so results can be compared
    app = build_app(load_model())
    if "--langsmith" in sys.argv:
        run_in_langsmith(app)
    else:
        run_locally(app, UNSEEN if "--unseen" in sys.argv else CASES)


if __name__ == "__main__":
    main()
