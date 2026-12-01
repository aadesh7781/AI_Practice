from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    counter: int
    result: str


def increment(state: AgentState):
    current_value = state["counter"]

    print(f"Current value: {current_value}")

    return {
        "counter": current_value + 1
    }


def check_condition(state: AgentState):

    if state["counter"] < 5:
        return "continue"

    return "finish"


builder = StateGraph(AgentState)

builder.add_node("increment", increment)

builder.add_edge(START, "increment")

builder.add_conditional_edges(
    "increment",
    check_condition,
    {
        "continue": "increment",
        "finish": END
    }
)

graph = builder.compile()

result = graph.invoke({
    "counter": 0,
    "result": ""
})

print("\nFinal state:", result)