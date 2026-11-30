from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    query: str
    category: str
    result: str


def classify_query(state: AgentState):
    query = state["query"].lower()

    if "multiply" in query or "calculate" in query:
        category = "math"

    elif "what is" in query or "explain" in query:
        category = "factual"

    else:
        category = "unclear"

    return {"category": category}


def calculator_node(state: AgentState):
    return {"result": "Routing to calculator."}


def retrieval_node(state: AgentState):
    return {"result": "Routing to document retrieval."}


def clarification_node(state: AgentState):
    return {"result": "Please clarify your question."}

def route_query(state: AgentState):
    if state["category"] == "math":
        return "calculator"

    elif state["category"] == "factual":
        return "retrieval"

    return "clarification"


builder = StateGraph(AgentState)

builder.add_node("classify", classify_query)
builder.add_node("calculator", calculator_node)
builder.add_node("retrieval", retrieval_node)
builder.add_node("clarification", clarification_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_query,
    {
        "calculator": "calculator",
        "retrieval": "retrieval",
        "clarification": "clarification"
    }
)

builder.add_edge("calculator", END)
builder.add_edge("retrieval", END)
builder.add_edge("clarification", END)

graph = builder.compile()

result = graph.invoke({
    "query": "Calculate 25 multiplied by 16",
    "category": "",
    "result": ""
})

print(result)

