import pytest
from langchain.messages import HumanMessage

import shop


def call(tool, said: str, **args) -> str:
    return tool.func(**args, state={"messages": [HumanMessage(said)]})


def book(said: str, **changes) -> str:
    args = {"name": "Sara", "phone": "0501234567", "area": "JVC", "job_type": "leak repair"}
    return call(shop.book_job, said, **args | {"date": "2026-12-15", "time": "10:00"} | changes)


SARA = "I'm Sara, 050 123 4567, in JVC. Please book tomorrow at 10am."


def test_calendar_leaves_out_past_and_taken_slots():
    reply = call(shop.check_calendar, "I'm in JLT", area="JLT", date="2026-12-14")
    assert "no normal slots" in reply
    assert "Emergency: 22:00 " in reply  # 20:00 is Omar's


def test_closed_friday_offers_the_next_open_day():
    reply = call(shop.check_calendar, "JBR, this Friday", area="JBR", date="2026-12-18")
    assert "closed" in reply and "Saturday 19 December" in reply


def test_model_cannot_swap_an_uncovered_area_for_a_covered_one():
    reply = call(shop.check_calendar, "I live in Deira", area="Al Barsha", date="2026-12-15")
    assert reply.startswith("REFUSED")


def test_model_cannot_check_a_different_day_from_the_one_asked_for():
    reply = call(shop.check_calendar, "JLT on Saturday", area="JLT", date="2026-12-15")
    assert "2026-12-19" in reply and reply.startswith("REFUSED")


def test_booking_is_saved_and_the_slot_is_taken():
    assert book(SARA).startswith("BOOKED BK-004")
    assert shop.bookings[-1]["area"] == "Jumeirah Village Circle"
    assert "10:00" not in shop.free_slots("2026-12-15")
    assert book(SARA).startswith("NOT BOOKED")


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "Invented"},
        {"phone": "0500000000"},
        {"job_type": "air conditioning"},
        {"time": "09:00"},
        {"time": "08:00"},  # Priya's slot
        {"date": "2026-12-18"},  # Friday
    ],
)
def test_bad_bookings_are_refused(changes):
    assert book(SARA, **changes).startswith("NOT BOOKED")
    assert len(shop.bookings) == 3


def test_booking_lookup_needs_the_phone_number_the_customer_gave():
    priya = {"phone": "0553334444"}
    assert call(shop.find_my_booking, "When is Priya's visit?", **priya).startswith("REFUSED")
    assert "BK-002" in call(shop.find_my_booking, "My number is 055 333 4444", **priya)


@pytest.mark.parametrize(
    ("text", "times"),
    [
        ("10am or 2:30 pm", {"10:00", "14:30"}),
        ("12am, 12pm", {"00:00", "12:00"}),
        ("14:00", {"14:00"}),
    ],
)
def test_clock_times(text, times):
    assert shop.clock_times(text) == times
