import operator
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    documents: Annotated[list, operator.add]


def retrieve_document_a(state: AgentState):
    print("Retrieving Document A...")
    return {"documents": ["Document A"]}


def retrieve_document_b(state: AgentState):
    print("Retrieving Document B...")
    return {"documents": ["Document B"]}


builder = StateGraph(AgentState)

builder.add_node("retrieve_a", retrieve_document_a)
builder.add_node("retrieve_b", retrieve_document_b)

builder.add_edge(START, "retrieve_a")
builder.add_edge("retrieve_a", "retrieve_b")
builder.add_edge("retrieve_b", END)

graph = builder.compile()

result = graph.invoke({
    "documents": []
})

print("\nFinal documents:")
print(result["documents"])
