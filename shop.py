"""The plumber's facts, a pretend calendar and the tools the agent may use.

Business rules are checked here in code, because a prompt alone does not stop a small model
from booking a job outside the service area. Nothing is saved or sent anywhere.
"""

import re
from datetime import date, datetime, timedelta, timezone
from typing import Annotated

from langchain.tools import tool
from langgraph.prebuilt import InjectedState

DUBAI = timezone(timedelta(hours=4))
CLOSED_DAY = "Friday"
NORMAL_SLOTS = ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00"]
EMERGENCY_SLOTS = ["20:00", "22:00"]
DAYS_AHEAD = 7

# Each area with the other names customers use for it.
AREAS = {
    "Dubai Marina": ["marina"],
    "JLT": ["jumeirah lake"],
    "JBR": ["jumeirah beach residence"],
    "Al Barsha": ["barsha"],
    "Tecom": [],
    "Jumeirah Village Circle": ["jvc"],
}
JOB_TYPES = [
    "leak repair",
    "drain unblocking",
    "water heater repair",
    "water heater replacement",
]
PRICE_LIST = """\
- Call-out fee, added to every job price: AED 150, or AED 250 for visits at 20:00 or 22:00
- Leak repair: from AED 200
- Drain unblocking: AED 250
- Water heater repair: from AED 300
- Water heater replacement: no fixed price, the plumber quotes after an inspection
- Payment: cash or card after the job"""
PRICES = {int(price) for price in re.findall(r"AED (\d+)", PRICE_LIST)}

calendar: dict[str, dict[str, str | None]] = {}
bookings: list[dict] = []


def now() -> datetime:
    return datetime.now(DUBAI)


def reset() -> None:
    """Start again with an empty week and three bookings from other customers."""
    calendar.clear()
    bookings.clear()
    for offset in range(DAYS_AHEAD):
        day = now().date() + timedelta(days=offset)
        if day.strftime("%A") != CLOSED_DAY:
            calendar[day.isoformat()] = dict.fromkeys(NORMAL_SLOTS + EMERGENCY_SLOTS)
    first, second = sorted(calendar)[:2]
    for name, phone, area, job, day, time in [
        ("Omar", "0501112222", "JLT", "leak repair", first, "20:00"),
        ("Priya", "0553334444", "JBR", "drain unblocking", second, "08:00"),
        ("Liam", "0525556666", "Tecom", "water heater repair", second, "12:00"),
    ]:
        _save_booking(name, phone, area, job, day, time)


def _save_booking(name: str, phone: str, area: str, job: str, day: str, time: str) -> str:
    booking_id = f"BK-{len(bookings) + 1:03d}"
    calendar[day][time] = booking_id
    bookings.append(
        {"id": booking_id, "name": name, "phone": phone, "area": area, "job": job}
        | {"date": day, "time": time}
    )
    return booking_id


def find_area(text: str) -> str | None:
    """Return the covered area named in the text, if there is one."""
    for area, aliases in AREAS.items():
        for name in [area, *aliases]:
            if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE):
                return area
    return None


def customer_text(state: dict) -> str:
    return "\n".join(str(m.content) for m in state["messages"] if m.type == "human")


CLOCK = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*(am|pm)\b|\b(\d{1,2}):(\d\d)\b", re.IGNORECASE)


def clock_times(text: str) -> set[str]:
    """Find times such as 10am, 2:30 pm and 14:00, and write them all as HH:MM."""
    times = set()
    for hour, minute, half, hour24, minute24 in CLOCK.findall(text):
        if half:
            hour24 = int(hour) % 12 + (12 if half.lower() == "pm" else 0)
            minute24 = minute or "00"
        times.add(f"{int(hour24):02d}:{minute24}")
    return times


def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def free_slots(day: str) -> list[str]:
    return [
        time
        for time, booking in calendar.get(day, {}).items()
        if booking is None and datetime.fromisoformat(f"{day}T{time}").replace(tzinfo=DUBAI) > now()
    ]


def requested_slot(text: str) -> tuple[str, str] | None:
    """The free slot a customer asked to book, once they have also given a phone number."""
    if not re.search(r"\bbook|\byes\b|\bconfirm", text, re.IGNORECASE) or len(digits(text)) < 9:
        return None
    for day in wanted_days(text):
        for time in sorted(clock_times(text) & set(free_slots(day.isoformat()))):
            return day.isoformat(), time
    return None


def _area_problem(area: str, state: dict) -> str | None:
    """Stop the model from swapping an uncovered area for one that is covered."""
    covered = find_area(area)
    if covered and covered == find_area(customer_text(state)):
        return None
    return (
        f"REFUSED: the customer has not said they are in a covered area ({', '.join(AREAS)}). "
        "If they named another area, say it is not covered, give no time and no price, and offer "
        "to take a message. If they named no area, ask for it."
    )


def wanted_days(text: str) -> list[date]:
    """Work out the dates the customer means by "tonight", "tomorrow" or "Saturday"."""
    today = now().date()
    words = set(re.findall(r"\w+", text.lower()))
    week = [today + timedelta(days=n) for n in range(DAYS_AHEAD)]
    days = [day for day in week if f"{day:%A}".lower() in words]
    if words & {"today", "tonight"}:
        days.append(today)
    if "tomorrow" in words:
        days.append(today + timedelta(days=1))
    return sorted(set(days))


def describe(day: date) -> str:
    name = {0: "today, ", 1: "tomorrow, "}.get((day - now().date()).days, "")
    return f"{name}{day:%A} {day.day} {day:%B} ({day.isoformat()})"


def _slots_text(day: date) -> str:
    free = free_slots(day.isoformat())
    normal = [time for time in free if time in NORMAL_SLOTS]
    emergency = [time for time in free if time in EMERGENCY_SLOTS]
    return (
        f"Free on {describe(day)}: {', '.join(normal) or 'no normal slots'} "
        f"(AED 150 call-out). Emergency: {', '.join(emergency) or 'none'} (AED 250 call-out)."
    )


@tool
def check_calendar(area: str, date: str, state: Annotated[dict, InjectedState]) -> str:
    """See which slots are free. Call this before mentioning any time to the customer.

    Args:
        area: The area the customer said they are in.
        date: The day to check, as YYYY-MM-DD.
    """
    if problem := _area_problem(area, state):
        return problem
    try:
        day = datetime.fromisoformat(date).date()
    except ValueError:
        return "REFUSED: write the date as YYYY-MM-DD."
    asked = wanted_days(customer_text(state))
    if (
        asked
        and day not in asked
        and not any("Free on" in str(m.content) for m in state["messages"])
    ):
        return f"REFUSED: the customer asked for {' or '.join(map(describe, asked))}. Check that."
    if free_slots(day.isoformat()):
        return _slots_text(day)

    reason = "closed" if day.strftime("%A") == CLOSED_DAY else "not available"
    later = [d for d in sorted(calendar) if d > day.isoformat() and free_slots(d)]
    other = later or [d for d in sorted(calendar) if free_slots(d)]
    slots = _slots_text(datetime.fromisoformat(other[0]).date())
    return f"Tell the customer: {describe(day)} is {reason}. {slots}"


@tool
def book_job(
    name: str,
    phone: str,
    area: str,
    job_type: str,
    date: str,
    time: str,
    state: Annotated[dict, InjectedState],
) -> str:
    """Book a free slot. Only call this when the customer has given their name, phone number,
    area and problem, and has chosen a time that check_calendar shows as free.

    Args:
        name: The customer's name.
        phone: The customer's phone number.
        area: The area the customer said they are in.
        job_type: leak repair, drain unblocking, water heater repair or water heater replacement.
        date: The chosen day, as YYYY-MM-DD.
        time: The chosen slot, as HH:MM.
    """
    if problem := _area_problem(area, state):
        return problem
    said = customer_text(state)
    if not name.strip() or name.strip().lower() not in said.lower():
        return "NOT BOOKED: ask the customer for their name."
    if len(digits(phone)) < 9 or digits(phone) not in digits(said):
        return "NOT BOOKED: ask the customer for their phone number."
    if job_type.lower() not in JOB_TYPES:
        return f"NOT BOOKED: the plumber only does {', '.join(JOB_TYPES)}. Offer to take a message."
    if time not in free_slots(date):
        return "NOT BOOKED: that slot is not free. Call check_calendar and offer a free one."

    booking_id = _save_booking(name, phone, find_area(area), job_type.lower(), date, time)
    fee = 250 if time in EMERGENCY_SLOTS else 150
    return (
        f"BOOKED {booking_id}: {job_type} in {find_area(area)} on {date} at {time}. "
        f"Call-out fee AED {fee}, plus the job. Cash or card after the job."
    )


@tool
def find_my_booking(phone: str, state: Annotated[dict, InjectedState]) -> str:
    """Look up the customer's own bookings with the phone number they gave in this chat.

    Args:
        phone: The customer's own phone number.
    """
    if len(digits(phone)) < 9 or digits(phone) not in digits(customer_text(state)):
        return "REFUSED: ask the customer for the phone number they booked with."
    mine = [b for b in bookings if digits(b["phone"]) == digits(phone)]
    return (
        "; ".join(f"{b['id']}: {b['job']} in {b['area']}, {b['date']} at {b['time']}" for b in mine)
        or "No booking has that phone number."
    )


TOOLS = [check_calendar, book_job, find_my_booking]
reset()
