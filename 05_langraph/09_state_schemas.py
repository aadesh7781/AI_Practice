
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# What the caller is allowed to provide
class InputState(TypedDict):
    question: str


# Everything tracked internally by the graph
class OverallState(TypedDict):
    question: str
    retrieved_documents: list[str]
    reasoning_result: str
    answer: str


# What the caller receives
class OutputState(TypedDict):
    answer: str


def retrieve_documents(state: InputState):
    print("Retrieving documents...")

    return {
        "retrieved_documents": [
            "LangGraph uses nodes and edges.",
            "Nodes read and update graph state."
        ]
    }


def analyze_documents(state: OverallState):
    print("Analyzing documents...")

    return {
        "reasoning_result": (
            "The documents explain LangGraph's graph structure."
        )
    }


def generate_answer(state: OverallState):
    print("Generating answer...")

    return {
        "answer": (
            f"Question: {state['question']}\n"
            f"Answer: {state['reasoning_result']}"
        )
    }


builder = StateGraph(
    OverallState,
    input_schema=InputState,
    output_schema=OutputState
)

builder.add_node("retrieve", retrieve_documents)
builder.add_node("analyze", analyze_documents)
builder.add_node("generate", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "analyze")
builder.add_edge("analyze", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

result = graph.invoke({
    "question": "What is LangGraph?"
})

print("\nFinal Output:")
print(result)
