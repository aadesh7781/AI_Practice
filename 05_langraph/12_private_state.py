
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# Public input schema
class InputState(TypedDict):
    question: str


# Main graph state
class OverallState(TypedDict):
    question: str
    analysis: str
    answer: str


# Private state for intermediate information
class PrivateState(TypedDict):
    retrieved_documents: list[str]


# Node 1: Retrieve documents
def retrieve_documents(state: InputState):

    print("Retrieving documents...")

    documents = [
        "LangGraph is used to build stateful AI workflows.",
        "LangGraph represents workflows using nodes and edges."
    ]

    # Write to private state
    return {
        "retrieved_documents": documents
    }


# Node 2: Analyze documents
def analyze_documents(state: PrivateState):

    print("Analyzing documents...")

    documents = state["retrieved_documents"]

    analysis = " ".join(documents)

    return {
        "analysis": analysis
    }


# Node 3: Generate answer
def generate_answer(state: OverallState):

    print("Generating answer...")

    answer = (
        f"Question: {state['question']}\n\n"
        f"Answer: {state['analysis']}"
    )

    return {
        "answer": answer
    }


# Build graph
builder = StateGraph(
    OverallState,
    input_schema=InputState
)

builder.add_node("retrieve", retrieve_documents)
builder.add_node("analyze", analyze_documents)
builder.add_node("generate", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "analyze")
builder.add_edge("analyze", "generate")
builder.add_edge("generate", END)

graph = builder.compile()


# Execute graph
result = graph.invoke({
    "question": "What is LangGraph?"
})

print("\nFinal Output:")
print(result)
