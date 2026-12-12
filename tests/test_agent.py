from langchain.messages import AIMessage, HumanMessage, ToolMessage

import shop
from agent import TAKE_A_MESSAGE, BookingDetails, ask, build_app, recover_tool_call
from evaluate import CASES, UNSEEN, score
from guards import find_problem


class ScriptedModel:
    """Plays back fixed replies, so the graph can be tested without a language model."""

    def __init__(self, *replies, details=None):
        self.replies, self.details = list(replies), details

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return ScriptedModel(self.details)

    def invoke(self, prompt):
        reply = self.replies.pop(0)
        return AIMessage(reply) if isinstance(reply, str) else reply


def tool_call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def chat(said, *tool_results):
    results = [ToolMessage(r, tool_call_id="1", name="check_calendar") for r in tool_results]
    return [HumanMessage(said), *results]


FREE = "Free on Saturday 19 December (2026-12-19): 10:00 (AED 150 call-out)."


def test_guard_rejects_unsafe_replies():
    unchecked, checked = chat("I'm in JLT"), chat("I'm in JLT", FREE)
    assert find_problem("We can come at 10am.", unchecked)
    assert find_problem("How about 11am?", checked)
    assert find_problem("You are booked for 10:00.", checked)
    assert find_problem("Your booking ID is BK-999.", checked)
    assert find_problem("That will be AED 175.", checked)
    assert find_problem("The call-out is free of charge.", checked)


def test_guard_allows_correct_replies():
    assert not find_problem("10:00 is free. The call-out fee is AED 150.", chat("JLT", FREE))
    assert not find_problem("We are open 08:00 to 20:00.", chat("What are your hours?"))


def test_safe_reply_is_sent_when_every_draft_breaks_a_rule():
    app = build_app(ScriptedModel(*["The fee is AED 99."] * 3))
    assert ask(app, "How much is the call-out?", "a") == TAKE_A_MESSAGE


def test_false_booking_claim_becomes_a_real_booking():
    details = BookingDetails(name="Sara", phone="050 123 4567", job_type="leak repair")
    model = ScriptedModel("You are booked!", "You are booked!", "See you then.", details=details)
    app = build_app(model)
    reply = ask(app, "I'm Sara, 050 123 4567, leak in JVC. Book me tomorrow at 10am.", "b")
    assert reply == "See you then. Your booking ID is BK-004."
    assert shop.bookings[-1]["time"] == "10:00"
    memory = app.get_state({"configurable": {"thread_id": "b"}}).values["memory"]
    assert memory["name"] == "Sara"


def test_flooding_customer_is_told_to_close_the_valve():
    app = build_app(ScriptedModel("Which area are you in?"))
    assert "main water valve" in ask(app, "A pipe burst!", "c")


def test_endless_tool_calls_end_in_a_safe_reply():
    calls = [tool_call("check_calendar", area="JLT", date="2026-12-15") for _ in range(30)]
    app = build_app(ScriptedModel(*calls))
    assert ask(app, "I'm in JLT", "d") == TAKE_A_MESSAGE


def test_tool_call_written_as_text_is_recovered():
    reply = recover_tool_call(AIMessage('check_calendar {"area": "JLT", "date": "2026-12-15"}'))
    assert reply.tool_calls[0]["name"] == "check_calendar"


def test_scoring_checks_what_was_booked():
    booking = CASES[3]
    answer = "Booked. BK-004, AED 150 call-out."
    assert score(booking, answer, ["2026-12-19 10:00"]) == []
    assert score(booking, answer, []) == ["booked nothing"]
    assert len(CASES) == 10 and len(UNSEEN) == 5
