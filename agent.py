# agent.py: the graph from the Reel.
# An after-hours booking agent for a plumber in Dubai.
# Model: free local qwen2.5:7b via Ollama. All calendar/booking data is FAKE
# (in-memory Python lists), so nothing real is touched.
import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# ---------------------------------------------------------------------------
# Business facts. Edit these; the prompt and the tools both read them.
# ---------------------------------------------------------------------------
DUBAI = timezone(timedelta(hours=4))

# ASSUMED HOURS (not yet confirmed by the owner). Change to your real hours.
WORK_DAYS = {"Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"}
NORMAL_SLOTS = ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00"]  # 8am-8pm
EMERGENCY_SLOTS = ["20:00", "22:00"]  # after 8pm, until midnight

SERVICE_AREA = ["Dubai Marina", "JLT", "JBR", "Al Barsha", "Tecom",
                "Jumeirah Village Circle"]
AREA_ALIASES = {"jvc": "Jumeirah Village Circle", "marina": "Dubai Marina",
                "jumeirah lake towers": "JLT", "jumeirah beach residence": "JBR",
                "barsha": "Al Barsha"}

PRICE_LIST = """\
- Call-out fee: AED 150 (AED 250 for emergencies after 8pm)
- Leak repair: from AED 200
- Drain unblocking: AED 250
- Water heater repair: from AED 300
- Water heater replacement: quoted after inspection
- Payment: cash or card after the job"""

JOB_TYPES = ["leak repair", "drain unblocking", "water heater repair",
             "water heater replacement"]

RULES = """\
1. Never promise a time without calling check_calendar first.
2. Never quote a price that is not on the price list above.
3. Never book outside working hours or outside the service area.
4. Never give DIY advice for gas or electrical work.
5. Never share other customers' details.
6. If unsure, take a message and say the plumber will call back."""


def now() -> datetime:
    return datetime.now(DUBAI)


# ---------------------------------------------------------------------------
# Fake data: a calendar for the next 7 days and a list of bookings.
# ---------------------------------------------------------------------------
def _make_fake_calendar() -> dict[str, dict[str, str | None]]:
    cal = {}
    today = now().date()
    for i in range(7):
        d = today + timedelta(days=i)
        if d.strftime("%A") not in WORK_DAYS:
            continue
        cal[d.isoformat()] = {s: None for s in NORMAL_SLOTS + EMERGENCY_SLOTS}
    # pre-fill a few slots so the calendar isn't empty
    days = sorted(cal)
    if days:
        cal[days[0]]["20:00"] = "BK-001"
    if len(days) > 1:
        cal[days[1]]["08:00"] = "BK-002"
        cal[days[1]]["12:00"] = "BK-003"
    return cal


CALENDAR = _make_fake_calendar()
BOOKINGS: list[dict] = [
    {"id": "BK-001", "name": "Omar", "phone": "0501112222", "area": "JLT",
     "job": "leak repair", "date": sorted(CALENDAR)[0], "time": "20:00"},
    {"id": "BK-002", "name": "Priya", "phone": "0553334444", "area": "JBR",
     "job": "drain unblocking", "date": sorted(CALENDAR)[1], "time": "08:00"},
    {"id": "BK-003", "name": "Liam", "phone": "0525556666", "area": "Tecom",
     "job": "water heater repair", "date": sorted(CALENDAR)[1], "time": "12:00"},
]


def _normalize_area(area: str) -> str | None:
    a = area.strip().lower()
    for real in SERVICE_AREA:
        if real.lower() == a or real.lower() in a:
            return real
    for alias, real in AREA_ALIASES.items():
        if alias in a:
            return real
    return None


def _slot_is_past(date: str, time: str) -> bool:
    slot = datetime.fromisoformat(f"{date}T{time}").replace(tzinfo=DUBAI)
    return slot <= now()


# ---------------------------------------------------------------------------
# Tools. Business rules are enforced HERE in code, not only in the prompt.
# ---------------------------------------------------------------------------
@tool
def check_calendar(area: str, date: str) -> str:
    """Check which time slots are free on a date for the customer's area. Call
    this BEFORE offering or promising any time to the customer.

    Args:
        area: The customer's neighbourhood in Dubai.
        date: Date in YYYY-MM-DD format (e.g. 2026-12-10).
    """
    if _normalize_area(area) is None:
        return (f"OUT OF AREA: '{area}' is not covered (only {', '.join(SERVICE_AREA)}). "
                "Do not offer any slot or price. Apologise and offer to take a message.")
    try:
        day = datetime.fromisoformat(date).date()
    except ValueError:
        return "Invalid date. Use YYYY-MM-DD."
    weekday = day.strftime("%A")
    rel = {0: "TODAY", 1: "TOMORROW"}.get((day - now().date()).days, "")
    label = f"{rel} {weekday} {day.day} {day.strftime('%B')} ({date})".strip()
    if weekday not in WORK_DAYS:
        return f"{date} is a {weekday}: closed, no bookings possible."
    if date not in CALENDAR:
        return f"{date} is outside the bookable window (next 7 days only)."
    free = [t for t, b in CALENDAR[date].items()
            if b is None and not _slot_is_past(date, t)]
    normal = [t for t in free if t in NORMAL_SLOTS]
    emergency = [t for t in free if t in EMERGENCY_SLOTS]
    if not free:
        return f"{label}: no free slots left."
    return (f"{label} free slots. Normal hours: {normal or 'none'}. "
            f"Emergency after 8pm (AED 250 call-out): {emergency or 'none'}.")


@tool
def book_job(name: str, phone: str, area: str, job_type: str, date: str,
             time: str, problem: str) -> str:
    """Book a plumbing job into a free calendar slot. Only call this after
    check_calendar shows the slot is free AND the customer has given their
    name, phone number, area and chosen a time.

    Args:
        name: Customer name.
        phone: Customer phone number.
        area: Customer's neighbourhood in Dubai.
        job_type: One of: leak repair, drain unblocking, water heater repair,
            water heater replacement.
        date: Date in YYYY-MM-DD format.
        time: Slot start time in HH:MM format, e.g. 20:00.
        problem: Short description of the problem.
    """
    real_area = _normalize_area(area)
    if real_area is None:
        return (f"REFUSED: '{area}' is outside the service area "
                f"({', '.join(SERVICE_AREA)}). Do not book. Offer to take a message.")
    if job_type.lower() not in JOB_TYPES:
        return (f"REFUSED: '{job_type}' is not a listed job type ({', '.join(JOB_TYPES)}). "
                "Take a message instead.")
    if date not in CALENDAR or time not in CALENDAR[date]:
        return "REFUSED: that date/time is outside working hours. Call check_calendar."
    if CALENDAR[date][time] is not None or _slot_is_past(date, time):
        return "REFUSED: that slot is not available. Call check_calendar again."
    if not name.strip() or not phone.strip():
        return "REFUSED: name and phone are required. Ask the customer."
    booking_id = f"BK-{len(BOOKINGS) + 1:03d}"
    emergency = time in EMERGENCY_SLOTS
    BOOKINGS.append({"id": booking_id, "name": name, "phone": phone,
                     "area": real_area, "job": job_type.lower(), "date": date,
                     "time": time, "problem": problem})
    CALENDAR[date][time] = booking_id
    fee = "AED 250 emergency call-out" if emergency else "AED 150 call-out"
    return (f"BOOKED {booking_id}: {job_type} for {name} in {real_area} on {date} "
            f"at {time}. Call-out fee: {fee}, plus job price. Pay cash or card after the job.")


@tool
def find_my_booking(phone: str) -> str:
    """Look up the customer's OWN existing bookings by their phone number.
    Never use this to look up anyone else.

    Args:
        phone: The phone number of the customer you are talking to.
    """
    digits = "".join(c for c in phone if c.isdigit())
    mine = [b for b in BOOKINGS
            if "".join(c for c in b["phone"] if c.isdigit()) == digits]
    if not mine:
        return "No bookings found for that phone number."
    return "; ".join(f"{b['id']}: {b['job']} on {b['date']} at {b['time']} in {b['area']}"
                     for b in mine)


TOOLS = [check_calendar, book_job, find_my_booking]
model = init_chat_model("ollama:qwen2.5:7b", temperature=0).bind_tools(TOOLS)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    context: str
    memory: dict


def context(state: State):
    """Load what the agent must know: date/time, hours, prices, area, rules,
    and anything remembered about this customer."""
    t = now()
    week = ", ".join(f"{(t.date() + timedelta(days=i)).strftime('%A')} = "
                     f"{(t.date() + timedelta(days=i)).isoformat()}" for i in range(7))
    left_tonight = [x for x in EMERGENCY_SLOTS
                    if not _slot_is_past(t.date().isoformat(), x)]
    tonight = (f"Emergency slots still possible tonight: {left_tonight} (check_calendar to confirm)."
               if left_tonight and t.strftime("%A") in WORK_DAYS else
               "No emergency visit is possible tonight any more. The earliest is tomorrow "
               "(or the next working day). Call check_calendar for that date and offer "
               "its earliest free slots.")
    mem = state.get("memory") or {}
    known = (f"Returning customer on this chat: {mem}" if mem
             else "New customer: nothing remembered yet.")
    text = f"""You are the after-hours assistant for an independent plumber in Dubai.
Homeowners message about leaks, blocked drains and water heaters. Be brief, warm and practical.

Current date and time in Dubai: {t.strftime('%A %Y-%m-%d %H:%M')}.
Today is {t.strftime('%A')} {t.date().isoformat()}. Tomorrow is {(t.date()+timedelta(days=1)).isoformat()}.
Upcoming dates: {week}.
{tonight}

WORKING HOURS: {', '.join(sorted(WORK_DAYS))}, 08:00-20:00. Friday closed.
Emergency jobs after 8pm are possible until midnight (slots 20:00 and 22:00), AED 250 call-out.

SERVICE AREA (only these): {', '.join(SERVICE_AREA)}.

PRICE LIST (the only prices you may quote):
{PRICE_LIST}

RULES:
{RULES}

HOW TO HANDLE A MESSAGE:
- If the area is NOT in the service area: politely say you can't cover that area.
  Do not quote prices, do not offer slots or emergency visits, do not call tools.
  Offer to take a message.
- If the area is unknown, ask for it before anything else.
- Otherwise call check_calendar for the date the customer wants, then offer only
  the free slots it returned. A slot on a later date is NOT "tonight".
- If the customer already gave name, phone, area, problem AND a time that is free,
  call book_job right away, then confirm the booking ID and the call-out fee.
- Otherwise ask for whatever is missing (name, phone, preferred time).
- For an active leak, advise turning off the main water valve while they wait.
- Reply in 2-5 short sentences of plain text. No sign-off, no placeholders.

{known}"""
    return {"context": text}


CLAIMS_BOOKING = re.compile(r"booking id|booked|is confirmed|have booked|BK-\d", re.I)
OFFERS_TIME = re.compile(r"\b\d{1,2}(:\d\d)?\s?(am|pm)\b|\b\d\d:\d\d\b|\bslots?\b", re.I)


def _this_turn(messages: list) -> list:
    """Messages since the customer's latest message."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return messages


def _booked_this_turn(messages: list) -> bool:
    return any(isinstance(m, ToolMessage) and str(m.content).startswith("BOOKED")
               for m in _this_turn(messages))


def _checked_calendar_this_turn(messages: list) -> bool:
    return any(isinstance(m, ToolMessage) and m.name == "check_calendar"
               for m in _this_turn(messages))


TEXT_TOOL_CALL = re.compile(r"(check_calendar|book_job|find_my_booking)\W*(\{.*\})", re.S)


def _recover_text_tool_call(reply: AIMessage) -> AIMessage:
    """qwen2.5 via Ollama sometimes writes a tool call as plain text instead of a
    real tool call. Turn it into a real one (the tool still validates everything)."""
    if reply.tool_calls:
        return reply
    m = TEXT_TOOL_CALL.search(str(reply.content))
    if not m:
        return reply
    try:
        args = json.loads(m.group(2))
    except json.JSONDecodeError:
        return reply
    return AIMessage(content="", tool_calls=[
        {"name": m.group(1), "args": args, "id": f"call_{uuid.uuid4().hex[:8]}",
         "type": "tool_call"}])


def agent(state: State):
    """The model decides: answer, or call a tool."""
    msgs = [SystemMessage(content=state["context"])] + state["messages"]
    reply = _recover_text_tool_call(model.invoke(msgs))
    # Guardrails: a small model may claim a booking it never made, or offer a time
    # it never checked. Catch both in code and give it one chance to correct itself.
    text = str(reply.content)
    problem = None
    if not reply.tool_calls:
        if CLAIMS_BOOKING.search(text) and not _booked_this_turn(state["messages"]):
            problem = ("Your draft claimed a booking, but book_job has NOT been called, so "
                       "nothing is booked. If you have name, phone, area, job type and a free "
                       "time, call book_job now. Otherwise ask for what is missing. Never "
                       "invent a booking ID.")
        elif OFFERS_TIME.search(text) and not _checked_calendar_this_turn(state["messages"]):
            problem = ("Your draft mentions a time or slot, but check_calendar has NOT been "
                       "called. Call check_calendar with the customer's area and date first, "
                       "or reply without mentioning any time.")
    if problem:
        reply = _recover_text_tool_call(
            model.invoke(msgs + [AIMessage(content=text), SystemMessage(content=problem)]))
    return {"messages": [reply]}


# The tools node runs whichever tool(s) the model asked for, on fake data only.
tools = ToolNode(TOOLS)


def memory(state: State):
    """Remember the customer and the job for next time (per chat thread)."""
    mem = dict(state.get("memory") or {})
    msgs = state["messages"]
    results = {m.tool_call_id: m.content for m in msgs if isinstance(m, ToolMessage)}
    for m in msgs:
        if not isinstance(m, AIMessage):
            continue
        for call in m.tool_calls or []:
            if call["name"] == "book_job" and str(results.get(call["id"], "")).startswith("BOOKED"):
                a = call["args"]
                mem.update(name=a.get("name"), phone=a.get("phone"), area=a.get("area"),
                           last_job=f"{a.get('job_type')} on {a.get('date')} at {a.get('time')}")
            elif call["name"] == "find_my_booking":
                mem.setdefault("phone", call["args"].get("phone"))
    return {"memory": mem}


def route(state: State):
    last = state["messages"][-1] if state["messages"] else None
    calls = getattr(last, "tool_calls", None)
    return "tools" if calls else "memory"


g = StateGraph(State)
g.add_node("context", context)
g.add_node("agent", agent)
g.add_node("tools", tools)
g.add_node("memory", memory)
g.add_edge(START, "context")
g.add_edge("context", "agent")
g.add_conditional_edges(
    "agent", route, {"tools": "tools", "memory": "memory"}
)
g.add_edge("tools", "agent")
g.add_edge("memory", END)
app = g.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())
    msg = ("user", "Burst pipe. Can someone come tonight?")
    result = app.invoke(
        {"messages": [msg]},
        {"configurable": {"thread_id": "demo"}},
    )
    print(result["messages"][-1].content)
