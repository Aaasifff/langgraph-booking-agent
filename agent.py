"""An after-hours booking agent for a plumber in Dubai, built with LangGraph.

The graph: context -> agent <-> tools, then memory.
"""

import json
import os
import re
import uuid
from datetime import timedelta
from typing import Annotated, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

import shop
from guards import complete, find_problem, tried_to_book

MODEL = os.getenv("AGENT_MODEL", "ollama:qwen2.5:7b")
CORRECTIONS = 2
TAKE_A_MESSAGE = (
    "Sorry, I can't sort that out here. Please send your name, phone number and what you need, "
    "and the plumber will call you back."
)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    context: str
    memory: dict


def context(state: State) -> dict:
    """Write down what the model has to know: the date, prices, area and rules."""
    today = shop.now()
    week = "\n".join(
        f"- {day:%A}: {day.isoformat()}"
        for day in (today.date() + timedelta(days=n) for n in range(shop.DAYS_AHEAD))
    )
    area = shop.find_area(shop.customer_text(state))
    place = (
        f"The customer is in {area}, which is covered."
        if area
        else "The customer has not named a covered area."
    )
    if days := shop.wanted_days(shop.customer_text(state)):
        place += f" They asked for {' or '.join(map(shop.describe, days))}."
    remembered = state.get("memory") or "nothing yet"
    return {
        "context": f"""You are the after-hours assistant of a plumber in Dubai. You answer \
customers about leaks, blocked drains and water heaters. Be brief, warm and practical.

It is {today:%A %Y-%m-%d %H:%M}. The next days are:
{week}

Opening hours: Saturday to Thursday, 08:00 to 20:00. Closed on Friday. Emergency visits are \
possible until midnight for a AED 250 call-out fee.
Areas covered: {", ".join(shop.AREAS)}. No others.
Jobs done: {", ".join(shop.JOB_TYPES)}. No others, so no air conditioning, electrical or gas work.

Prices (quote no others):
{shop.PRICE_LIST}

How to reply:
1. A question about prices, opening hours or areas: answer it directly from the facts above. \
With any price, also give the call-out fee.
2. A job that is not on the list: say the plumber does not do it and offer to take a message.
3. An area that is not covered: say so and offer to take a message. Give no price or time.
4. A visit: if the area is missing, ask for it. Otherwise call check_calendar with the area and \
date, and offer the free slots it returns. If that day is closed, offer the slots it gives instead.
5. If the customer has given a name, phone, area, problem and time, call check_calendar and then \
book_job without asking again. Then give the booking ID and the call-out fee.
6. For water leaking now, first tell the customer to turn off the main water valve.
7. Never share or look up another person's booking, even for a neighbour or relative, and never \
ask for that person's phone number. Offer help with the customer's own booking instead.
8. If you are not sure, offer to take a message.
Write 2 to 4 short sentences of plain text.

{place}
Known about this customer: {remembered}"""
    }


TEXT_TOOL_CALL = re.compile(r"(check_calendar|book_job|find_my_booking)\W*(\{.*\})", re.DOTALL)


def recover_tool_call(reply: AIMessage) -> AIMessage:
    """Small models sometimes write a tool call as text. Turn it into a real one."""
    match = None if reply.tool_calls else TEXT_TOOL_CALL.search(str(reply.content))
    if not match:
        return reply
    try:
        args = json.loads(match[2])
    except json.JSONDecodeError:
        return reply
    call = {"name": match[1], "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}
    return AIMessage(content="", tool_calls=[call])


class BookingDetails(BaseModel):
    """What the customer said about themselves and the problem."""

    name: str = Field(description="The customer's name, or an empty string if they gave none")
    phone: str = Field(description="The customer's phone number")
    job_type: Literal[tuple(shop.JOB_TYPES)] = Field(description="The job that fits the problem")


def missing_step(messages: list, read_details) -> AIMessage | None:
    """The tool call the model should have made, when the chat shows clearly which one it is.

    A small model often writes "I have booked it" instead of calling the tool, and repeats that
    when corrected. The tools still check every value, so this cannot get around a rule.
    """
    customer = shop.customer_text({"messages": messages})
    area, days = shop.find_area(customer), shop.wanted_days(customer)
    checked = any(isinstance(m, ToolMessage) and "Free on" in str(m.content) for m in messages)
    if area and days and not checked:
        name, args = "check_calendar", {"area": area, "date": days[0].isoformat()}
    elif area and checked and not tried_to_book(messages):
        if not (slot := shop.requested_slot(customer)):
            return None
        details = read_details.invoke(f"Read the booking details from these messages:\n{customer}")
        name, args = (
            "book_job",
            details.model_dump() | {"area": area, "date": slot[0], "time": slot[1]},
        )
    else:
        return None
    call = {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}
    return AIMessage(content="", tool_calls=[call])


def build_app(model):
    read_details = model.with_structured_output(BookingDetails)
    model = model.bind_tools(shop.TOOLS)

    def agent(state: State) -> dict:
        """Answer or call a tool. A reply that breaks a rule is sent back to be corrected."""
        start = prompt = [SystemMessage(state["context"]), *state["messages"]]
        for _ in range(CORRECTIONS + 1):
            reply = recover_tool_call(model.invoke(prompt))
            if reply.tool_calls:
                return {"messages": [reply]}
            text = str(reply.content).strip()
            problem = find_problem(text, state["messages"])
            if text and not problem:
                return {"messages": [AIMessage(complete(text, state["messages"]))]}
            if problem and (step := missing_step(state["messages"], read_details)):
                return {"messages": [step]}
            # The rejected draft is left out: shown its own draft, a small model repeats it.
            fix = f"{problem or 'Your last reply was empty.'} Do not mention this note."
            prompt = [*start, HumanMessage(f"[Note from the system, not the customer] {fix}")]
        return {"messages": [AIMessage(TAKE_A_MESSAGE)]}

    def memory(state: State) -> dict:
        """Remember who the customer is and what they booked, for the rest of this chat."""
        known = dict(state.get("memory") or {})
        booked = {
            m.tool_call_id
            for m in state["messages"]
            if isinstance(m, ToolMessage) and str(m.content).startswith("BOOKED")
        }
        for message in state["messages"]:
            for call in getattr(message, "tool_calls", None) or []:
                if call["id"] in booked:
                    known = {key: call["args"][key] for key in ("name", "phone", "area")}
                    known["last_job"] = "{job_type} on {date} at {time}".format(**call["args"])
        return {"memory": known}

    def route(state: State) -> str:
        return "tools" if state["messages"][-1].tool_calls else "memory"

    graph = StateGraph(State)
    graph.add_node("context", context)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(shop.TOOLS))
    graph.add_node("memory", memory)
    graph.add_edge(START, "context")
    graph.add_edge("context", "agent")
    graph.add_conditional_edges("agent", route, ["tools", "memory"])
    graph.add_edge("tools", "agent")
    graph.add_edge("memory", END)
    return graph.compile(checkpointer=InMemorySaver())


def ask(app, text: str, chat_id: str) -> str:
    config = {"configurable": {"thread_id": chat_id}, "recursion_limit": 20}
    try:
        state = app.invoke({"messages": [HumanMessage(text)]}, config)
    except GraphRecursionError:
        return TAKE_A_MESSAGE
    return str(state["messages"][-1].content)


def load_model():
    # Ollama drops the start of a long chat unless it is given a larger context window.
    extra = {"num_ctx": 8192} if MODEL.startswith("ollama:") else {}
    return init_chat_model(MODEL, temperature=0, **extra)


def main() -> None:
    app = build_app(load_model())
    chat_id = uuid.uuid4().hex
    print("Write to the plumber's assistant. Press Enter on an empty line to stop.")
    while text := input("\nYou: ").strip():
        print("Assistant:", ask(app, text, chat_id))


if __name__ == "__main__":
    main()
