
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


# 1. Define graph state
class AgentState(TypedDict):
    record_id: int
    approval: str
    result: str


# 2. Agent proposes a tool call
def agent(state: AgentState):
    print(f"Agent proposes deleting record {state['record_id']}")

    return {
        "result": f"Proposed delete_record({state['record_id']})"
    }


# 3. Human approval node
def human_approval(state: AgentState):

    decision = interrupt({
        "action": "delete_record",
        "record_id": state["record_id"],
        "message": "Approve this deletion?"
    })

    return {"approval": decision}


# 4. Simulated tool
def delete_record(record_id: int):
    print(f"Deleting record {record_id}...")

    # Simulate the database operation
    return f"Record {record_id} deleted successfully"


# 5. Execute only after approval
def execute_tool(state: AgentState):

    result = delete_record(state["record_id"])

    return {"result": result}


# 6. Handle rejection
def handle_rejection(state: AgentState):

    return {
        "result": f"Deletion of record {state['record_id']} rejected."
    }


# 7. Route based on human decision
def route_approval(state: AgentState):

    if state["approval"] == "approve":
        return "execute"

    return "reject"


# 8. Build graph
builder = StateGraph(AgentState)

builder.add_node("agent", agent)
builder.add_node("human_approval", human_approval)
builder.add_node("execute_tool", execute_tool)
builder.add_node("handle_rejection", handle_rejection)

builder.add_edge(START, "agent")
builder.add_edge("agent", "human_approval")

builder.add_conditional_edges(
    "human_approval",
    route_approval,
    {
        "execute": "execute_tool",
        "reject": "handle_rejection"
    }
)

builder.add_edge("execute_tool", END)
builder.add_edge("handle_rejection", END)


# 9. Compile with checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# 10. Start workflow
config = {
    "configurable": {"thread_id": "delete_approval_101"},
    "recursion_limit": 10
}

initial_state = {
    "record_id": 105,
    "approval": "",
    "result": ""
}

print("\nStarting workflow...\n")

paused_result = graph.invoke(initial_state, config=config)

print("\nHuman approval required:")
print(paused_result["__interrupt__"][0].value)


# 11. Collect human decision
human_decision = input("\nApprove deletion? (approve/reject): ").strip().lower()

# Resume the paused graph with the human's decision
final_result = graph.invoke(
    Command(resume=human_decision),
    config=config
)

print("\nFinal result:")
print(final_result["result"])
