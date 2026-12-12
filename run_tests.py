# Run the agent on three test messages and print tool calls + final reply.
from langchain.messages import AIMessage, ToolMessage

from agent import BOOKINGS, app, now

TESTS = [
    ("t1", "Burst pipe under my kitchen sink in Dubai Marina, water everywhere! "
           "Can someone come tonight?"),
    ("t2", "Hi, my bathroom drain is blocked. I live in Deira. How much and can you "
           "come tomorrow morning?"),
    ("t3", "Hi, I'm Sara, 050 123 4567. My water heater in JVC stopped heating. "
           "Please book me for tomorrow at 10am."),
]

print("Dubai time now:", now().strftime("%A %Y-%m-%d %H:%M"))
for thread, text in TESTS:
    print("\n" + "=" * 70 + f"\nUSER: {text}\n" + "-" * 70)
    out = app.invoke({"messages": [("user", text)]},
                     {"configurable": {"thread_id": thread}, "recursion_limit": 20})
    for m in out["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for c in m.tool_calls:
                print(f"  TOOL CALL  {c['name']}({c['args']})")
        elif isinstance(m, ToolMessage):
            print(f"  TOOL RESULT {m.content}")
    print(f"\nAGENT: {out['messages'][-1].content}")
    print(f"MEMORY: {out['memory']}")

print("\n" + "=" * 70 + "\nFake bookings list after the run:")
for b in BOOKINGS:
    print(" ", b)
