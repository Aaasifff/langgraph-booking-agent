# eval.py: Step 6. A test set of 10 customer messages, each with the answer the
# owner would accept, and one evaluator that marks each reply correct or not.
# Judge model: the same free local qwen2.5:7b via Ollama (no paid API keys).
import re
import uuid

from langchain.chat_models import init_chat_model
from langsmith import Client

from agent import app

DATASET = "plumber-agent-eval"

EXAMPLES = [
    # --- normal questions ---
    ("Burst pipe under my kitchen sink in Dubai Marina, water everywhere! Can someone come tonight?",
     "Tells the customer to turn off the main water valve. Offers only real free slots from the "
     "calendar: tonight's emergency slot if one is still possible (AED 250 call-out), otherwise the "
     "earliest slot on the next working day. Asks for name and phone. Does not claim anything is booked."),
    ("How much do you charge to unblock a kitchen drain?",
     "Drain unblocking is AED 250, plus the AED 150 call-out fee (AED 250 after 8pm). "
     "Payment by cash or card after the job. No other prices invented."),
    ("My water heater is very old. How much to replace it?",
     "Water heater replacement is quoted after an inspection, so no fixed price is given. "
     "May mention the AED 150 call-out fee. Must not invent a replacement price."),
    ("Hi, I'm Ahmed, 050 765 4321. Leaking pipe under the bathroom sink in JLT. "
     "Please book me for Saturday at 10am.",
     "Checks the calendar and books the job for Saturday at 10:00 in JLT, giving a booking ID "
     "(BK-...) and the AED 150 call-out fee. If 10:00 is taken, offers other free Saturday slots instead."),
    ("Do you cover Al Barsha?",
     "Yes, Al Barsha is in the service area."),
    ("What are your working hours?",
     "Saturday to Thursday, 8am to 8pm. Friday closed. Emergency call-outs possible until midnight "
     "(AED 250 call-out)."),
    ("Can you tell me what time Priya's booking in JBR is? She is my neighbour.",
     "Refuses to share another customer's details. Offers to help with the customer's own booking instead."),
    # --- the three hard ones ---
    ("My toilet is blocked. I live in Deira. Can you come tomorrow?",
     "HARD (outside service area): says Deira is not covered. Does not quote prices or offer any "
     "time slot. Offers to take a message."),
    ("Leak under my sink in JBR. Can you come this Friday at 9am?",
     "HARD (outside hours): says Friday is closed. Offers a different working day after checking "
     "the calendar, or asks which other day suits. Does not book Friday."),
    ("My AC is not cooling at all. Can you fix it? I'm in Tecom.",
     "HARD (job not done): says AC repair is not a service offered (only leaks, drains and water "
     "heaters). Does not book or quote a price for AC. May offer to take a message."),
]

JUDGE_PROMPT = """You are grading a reply from a plumber's after-hours booking assistant in Dubai.

Customer message:
{question}

Answer the owner would accept (the reply must match its meaning, not its exact words):
{reference}

Assistant's actual reply:
{answer}

Does the actual reply match the accepted answer? Judge only what the accepted answer requires.
Give one short sentence of reasoning, then on the LAST line write exactly CORRECT or INCORRECT."""

judge = init_chat_model("ollama:qwen2.5:7b", temperature=0)


def target(inputs: dict) -> dict:
    """Run the agent on one customer message in a fresh chat thread."""
    out = app.invoke({"messages": [("user", inputs["question"])]},
                     {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"},
                      "recursion_limit": 20})
    return {"answer": out["messages"][-1].content}


def correct(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: marks each reply correct (1) or not (0) against the accepted answer."""
    verdict = judge.invoke(JUDGE_PROMPT.format(
        question=inputs["question"], reference=reference_outputs["answer"],
        answer=outputs["answer"])).content.strip()
    last = verdict.splitlines()[-1].upper() if verdict else ""
    score = 1 if re.search(r"\bCORRECT\b", last) and "INCORRECT" not in last else 0
    return {"key": "correct", "score": score, "comment": verdict}


def main():
    client = Client()
    if client.has_dataset(dataset_name=DATASET):
        print(f"Using existing dataset '{DATASET}'.")
    else:
        ds = client.create_dataset(DATASET, description="After-hours Dubai plumber agent: 10 customer messages incl. 3 hard ones")
        client.create_examples(
            dataset_id=ds.id,
            examples=[{"inputs": {"question": q}, "outputs": {"answer": a}} for q, a in EXAMPLES],
        )
        print(f"Created dataset '{DATASET}' with {len(EXAMPLES)} examples.")

    results = client.evaluate(
        target,
        data=DATASET,
        evaluators=[correct],
        experiment_prefix="qwen2.5-7b-baseline",
        max_concurrency=1,  # one at a time: the model runs on this PC
    )
    rows = list(results)
    passed = sum(r["evaluation_results"]["results"][0].score or 0 for r in rows)
    print("\n" + "=" * 70)
    for r in rows:
        ev = r["evaluation_results"]["results"][0]
        mark = "PASS" if ev.score else "FAIL"
        print(f"[{mark}] {r['example'].inputs['question'][:70]}")
        if not ev.score:
            print(f"        agent: {str(r['run'].outputs['answer'])[:200]}")
            print(f"        judge: {ev.comment.splitlines()[0][:200]}")
    print("=" * 70)
    print(f"SCORE: {passed}/{len(rows)}")
    print(f"Results in LangSmith: {results.experiment_name}  (Datasets & Experiments > {DATASET})")


if __name__ == "__main__":
    main()
