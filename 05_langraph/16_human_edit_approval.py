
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

    return {
        "subject": "Interview Update",
        "body": "Hello, I would like to know the status of my interview.",
        "status": "pending_review"
    }


# -----------------------------------
# 3. Human review and editing
# -----------------------------------

def human_review(state: EmailState):

    print("\nWaiting for human review...")

    # This node restarts from the beginning on resume.
    # Keep everything before interrupt safe to repeat.

    review_data = interrupt({
        "message": "Review the email before sending.",
        "recipient": state["recipient"],
        "subject": state["subject"],
        "body": state["body"]
    })

    # Receive the human's decision and edited content.
    return {
        "approval": review_data["action"],
        "subject": review_data.get("subject", state["subject"]),
        "body": review_data.get("body", state["body"])
    }


# -----------------------------------
# 4. Conditional routing
# -----------------------------------

def approval_router(state: EmailState):

    if state["approval"] == "approved":
        return "send"

    return "reject"


# -----------------------------------
# 5. Simulate sending email
# -----------------------------------

def send_email(state: EmailState):

    print("\nSending email...")

    print("Recipient:", state["recipient"])
    print("Subject:", state["subject"])
    print("Body:", state["body"])

    # Simulated action: no actual email is sent.
    return {
        "status": "sent"
    }


# -----------------------------------
# 6. Reject email
# -----------------------------------

def reject_email(state: EmailState):

    print("\nEmail rejected.")

    return {
        "status": "rejected"
    }


# -----------------------------------
# 7. Build graph
# -----------------------------------

builder = StateGraph(EmailState)

builder.add_node("prepare", prepare_email)
builder.add_node("review", human_review)
builder.add_node("send", send_email)
builder.add_node("reject", reject_email)

builder.add_edge(START, "prepare")
builder.add_edge("prepare", "review")

builder.add_conditional_edges(
    "review",
    approval_router,
    {
        "send": "send",
        "reject": "reject"
    }
)

builder.add_edge("send", END)
builder.add_edge("reject", END)


# -----------------------------------
# 8. Configure checkpointing
# -----------------------------------

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# -----------------------------------
# 9. Configure thread
# -----------------------------------

config = {
    "configurable": {
        "thread_id": "email_edit_101"
    }
}


# -----------------------------------
# 10. Start graph execution
# -----------------------------------

initial_result = graph.invoke(
    {
        "recipient": "hr@example.com",
        "subject": "",
        "body": "",
        "approval": "",
        "status": "created"
    },
    config=config
)

print("\nEmail awaiting human review:")

for interruption in initial_result["__interrupt__"]:
    print(interruption.value)


# -----------------------------------
# 11. Collect human decision
# -----------------------------------

choice = input(
    "\nChoose: approve / edit / reject: "
).strip().lower()

if choice == "edit":

    print("\nEnter revised email details.")

    updated_subject = input("New subject: ")
    updated_body = input("New body: ")

    # Edited content is submitted with approval.
    human_response = {
        "action": "approved",
        "subject": updated_subject,
        "body": updated_body
    }

elif choice == "approve":

    human_response = {
        "action": "approved"
    }

elif choice == "reject":

    human_response = {
        "action": "rejected"
    }

else:
    raise ValueError("Invalid decision. Choose approve, edit or reject.")


# -----------------------------------
# 12. Resume graph execution
# -----------------------------------

final_result = graph.invoke(
    Command(resume=human_response),
    config=config
)

print("\nFinal status:", final_result["status"])

