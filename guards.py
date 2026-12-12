"""Checks on every reply before the customer sees it."""

import re

from langchain.messages import ToolMessage

from shop import (
    EMERGENCY_SLOTS,
    NORMAL_SLOTS,
    PRICES,
    clock_times,
    customer_text,
    find_area,
    requested_slot,
    wanted_days,
)

OPENING_HOURS = {"08:00", "20:00", "00:00"}

BOOKING_ID = re.compile(r"\bBK[-\w]*\d")
CLAIMS_BOOKING = re.compile(r"\bbooked\b|\bconfirmed\b|\bbooking (?:id|number)\b", re.IGNORECASE)
NOT_A_CLAIM = re.compile(r"\b(?:not|nothing|no|once|until|before|after|if)\b|n't\b", re.IGNORECASE)
WAIVES_FEE = re.compile(
    r"\bfree of charge\b|\bfor free\b|\bfree call-?out\b|\bit'?s free\b|\bno (?:call-?out )?fee\b"
    r"|\bwaive",
    re.IGNORECASE,
)


OFFERS_VISIT = re.compile(
    r"\b(?:can|could|will|'ll) (?:send|come|visit|arrange|have (?:a|the|our) plumber)\b",
    re.IGNORECASE,
)


COMES_NOW = re.compile(r"\b(?:send|come|be there)\b[^.?!]*\b(?:now|immediately|right away)\b", re.I)
PROMISES_TO_ACT = re.compile(
    r"\b(?:let me|let's|i'll|i will|i need to|i have to|i can) (?:first )?"
    r"(?:check|see|look|book)\b",
    re.IGNORECASE,
)
NOT_COVERED = re.compile(r"(?:n't|not|only) (?:currently )?(?:cover|serve)", re.IGNORECASE)
FLOODING = re.compile(r"\bburst|\bflood|water everywhere|pouring|gushing", re.IGNORECASE)
VALVE_ADVICE = "Please turn off the main water valve now to stop the water."


def complete(reply: str, messages: list) -> str:
    """Add what a customer must always be told, if the model left it out."""
    if FLOODING.search(customer_text({"messages": messages})) and "valve" not in reply.lower():
        reply = f"{VALVE_ADVICE} {reply}"
    last = messages[-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("BOOKED"):
        booking_id = BOOKING_ID.search(str(last.content))[0]
        if booking_id not in reply:
            reply = f"{reply} Your booking ID is {booking_id}."
    return reply


def tried_to_book(messages: list) -> bool:
    """Has book_job run since the customer's last message?"""
    for message in reversed(messages):
        if message.type == "human":
            return False
        if isinstance(message, ToolMessage) and message.name == "book_job":
            return True
    return False


def find_problem(reply: str, messages: list) -> str | None:
    """Return what is wrong with a reply and what to do instead, or None if it may be sent."""
    results = "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage))
    customer = customer_text({"messages": messages})
    area = find_area(customer)
    days = wanted_days(customer)
    if not area:
        next_step = "Say which areas are covered and offer to take a message. Mention no visit."
    elif "Free on" not in results:
        day = days[0].isoformat() if days else "the day they want"
        next_step = f"Call the check_calendar tool with area {area} and date {day}."
    else:
        next_step = (
            "Call the book_job tool if the customer gave a name, phone number, problem and one of "
            "the free times. If not, offer the free times and ask for what is missing."
        )

    if NOT_COVERED.search(reply) and not re.search(r"message|call", reply, re.IGNORECASE):
        return "Their area is not covered. Offer to take a message and do not ask for a time."
    if set(BOOKING_ID.findall(reply)) - set(BOOKING_ID.findall(results)):
        return f"That booking ID is invented. {next_step}"
    sentences = re.split(r"(?<=[.!?])\s+", reply)
    claims = any(CLAIMS_BOOKING.search(s) and not NOT_A_CLAIM.search(s) for s in sentences)
    if claims and not BOOKING_ID.search(results):
        return f"Nothing is booked yet. {next_step}"
    # Opening hours may be stated freely, until the customer is being offered real slots.
    known = clock_times(results) or OPENING_HOURS
    if unknown := clock_times(reply) - known:
        return f"The calendar has not shown {', '.join(sorted(unknown))} as free. {next_step}"
    if PROMISES_TO_ACT.search(reply):
        return f"Do it now instead of saying you will. {next_step}"
    if OFFERS_VISIT.search(reply) and "Free on" not in results:
        return f"You offered a visit without checking the calendar. {next_step}"
    prices = {int(p.replace(",", "")) for p in re.findall(r"AED\s*(\d[\d,]*)", reply)}
    if wrong := prices - PRICES:
        return f"AED {min(wrong)} is not on the price list. Quote only prices from the list."
    if WAIVES_FEE.search(reply):
        return "Nothing is free. The call-out fee always applies."
    offered = clock_times(reply)
    if offered & set(EMERGENCY_SLOTS) and not offered & set(NORMAL_SLOTS) and 150 in prices:
        return "Visits at 20:00 and 22:00 have a AED 250 call-out fee, not AED 150."
    if COMES_NOW.search(reply):
        return f"Nobody can come straight away, only at a free time. {next_step}"
    if area and "Free on" in results and requested_slot(customer) and not tried_to_book(messages):
        return "The customer has asked for a free slot and given a phone number, so book it."
    return None
