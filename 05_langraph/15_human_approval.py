
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


# -----------------------------------
# 1. Define graph state
# -----------------------------------

class EmailState(TypedDict):
    recipient: str
    subject: str
    body: str
    approval: str
    status: str


# -----------------------------------
# 2. Prepare email
# -----------------------------------

def prepare_email(state: EmailState):

    print("\nPreparing email...")

    print("Recipient:", state["recipient"])
    print("Subject:", state["subject"])

    return {
        "status": "pending_approval"
    }


# -----------------------------------
# 3. Request human approval
# -----------------------------------

def request_approval(state: EmailState):

    print("\nWaiting for human approval...")

    # Pause graph execution and request human input.
    # On resume, this node starts again from the beginning.
    # Keep operations before interrupt safe to repeat.
    decision = interrupt({
        "message": "Please review this email.",
        "recipient": state["recipient"],
        "subject": state["subject"],
        "body": state["body"]
    })

    # Receives the human's response after resume.
    return {
        "approval": decision
    }


# -----------------------------------
# 4. Simulate sending email
# -----------------------------------

def send_email(state: EmailState):

    print("\nEmail approved!")
    print("Sending email...")

    # Simulated action: no actual email is sent.
    return {
        "status": "sent"
    }


# -----------------------------------
# 5. Reject email
# -----------------------------------

def reject_email(state: EmailState):

    print("\nEmail rejected.")
    print("Email will not be sent.")

    return {
        "status": "rejected"
    }


# -----------------------------------
# 6. Conditional routing
# -----------------------------------

def approval_router(state: EmailState):

    if state["approval"] == "approved":
        return "send"

    return "reject"


# -----------------------------------
# 7. Build graph
# -----------------------------------

builder = StateGraph(EmailState)

builder.add_node("prepare", prepare_email)
builder.add_node("approval", request_approval)
builder.add_node("send", send_email)
builder.add_node("reject", reject_email)

builder.add_edge(START, "prepare")
builder.add_edge("prepare", "approval")

builder.add_conditional_edges(
    "approval",
    approval_router,
    {
        "send": "send",
        "reject": "reject"
    }
)

builder.add_edge("send", END)
builder.add_edge("reject", END)


# -----------------------------------
# 8. Add checkpointing
# -----------------------------------

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# -----------------------------------
# 9. Configure conversation thread
# -----------------------------------

config = {
    "configurable": {
        "thread_id": "email_approval_101"
    }
}


# -----------------------------------
# 10. Start graph execution
# -----------------------------------

initial_result = graph.invoke(
    {
        "recipient": "hr@example.com",
        "subject": "Interview Follow-up",
        "body": "Hello, I wanted to ask about my interview status.",
        "approval": "",
        "status": "created"
    },
    config=config
)

print("\nGraph paused for approval.")

print("Interrupt information:")
print(initial_result["__interrupt__"])


# -----------------------------------
# 11. Resume graph execution
# -----------------------------------

human_decision = input(
    "\nEnter approval (approved/rejected): "
).strip().lower()

final_result = graph.invoke(
    Command(resume=human_decision),
    config=config
)

print("\nFinal Graph State:")
print(final_result)

print("\nFinal Status:", final_result["status"])
