# LangGraph booking agent

An after-hours assistant for a plumber in Dubai. It answers questions, checks a calendar, books jobs and looks up a customer's own booking. It runs on a free local model through [Ollama](https://ollama.com).

![CI](https://github.com/Aaasifff/langgraph-booking-agent/actions/workflows/ci.yml/badge.svg)

![A real chat with the agent](docs/chat.png)

This is a learning project. The plumber, calendar and customers are made up, nothing is saved, and no messages are sent.

```mermaid
graph LR
    start([customer message]) --> context
    context --> agent
    agent -->|tool call| tools
    tools --> agent
    agent -->|checked reply| memory
    memory --> done([reply])
```

- **context** gives the model the date, prices, areas, rules and what it knows about the customer
- **agent** lets the model answer or call a tool, and checks the answer before it is sent
- **tools** are `check_calendar`, `book_job` and `find_my_booking`
- **memory** keeps the customer's details for the rest of the chat

## Guardrails

A 7B model does not reliably follow rules in a prompt. In early tests it offered an Al Barsha visit to a customer in Deira, and invented booking IDs. So the rules are also enforced in code:

- The tools refuse areas, days, names and phone numbers the customer did not give.
- A reply is blocked if it has a time the calendar did not return, a price that is not on the list, or a booking that does not exist. The model gets two chances to correct it, then a fixed "the plumber will call you back" message is sent.
- If the model says it booked a job without calling the tool, the graph reads the details as structured output and makes the call itself. The tool still checks every value.

## Run it

You need Python 3.11 or newer and Ollama.

```bash
ollama pull qwen2.5:7b
pip install -r requirements.txt
python agent.py
```

To record traces in LangSmith, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` first.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                        # tools, guardrails and graph, no model needed
python evaluate.py            # 10 customer messages, needs Ollama
python evaluate.py --unseen   # 5 more that were kept back
python evaluate.py --langsmith
```

Results with `qwen2.5:7b` on 12 December 2026:

| Test | Score |
|---|---|
| First version, marked by the same small model | 4/10 |
| This version, 10 messages used while improving it | 10/10 |
| This version, 5 messages kept back | 4/5 |

The two scoring methods differ, so 4/10 and 10/10 are not a like-for-like comparison. The small model marked some good answers wrong, so answers are now scored by rules on the text and on what was really booked. The one miss refused an uncovered area correctly but did not offer to take a message.

## Limits

- Fifteen messages is a small test. Real customers will find wording it handles badly.
- It understands today, tomorrow and weekday names, not "in two weeks".
- Anyone who knows a phone number can look up its booking. A real service would need to verify the caller.
- It understands English only.

The four-node graph started from a LangGraph tutorial skeleton. The tools, guardrails, tests and scoring were built on top of it.
