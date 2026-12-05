
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# ----------------------------------
# 1. Input schema
# ----------------------------------

class BaseQuestionState(TypedDict):
    question: str


class InputState(BaseQuestionState):
    pass


# ----------------------------------
# 2. Overall graph state
# ----------------------------------

class OverallState(BaseQuestionState):
    answer: str


# ----------------------------------
# 3. Private state
# ----------------------------------

class PrivateState(TypedDict):
    retrieved_documents: list[str]


# Combine input and private fields
# required by the analysis node.
class AnalysisInput(InputState, PrivateState):
    pass


# ----------------------------------
# 4. Output schema
# ----------------------------------

class OutputState(TypedDict):
    answer: str


# ----------------------------------
# 5. Retrieval node
# ----------------------------------

def retrieve_documents(state: InputState):

    print("\n[Node 1] Retrieving documents...")

    documents = [
        "LangGraph is a framework for building stateful AI workflows.",
        "LangGraph uses nodes and edges to control execution.",
        "LangGraph supports checkpointing and state persistence."
    ]

    print("Retrieved documents:", len(documents))

    # Return an intermediate private field
    return {
        "retrieved_documents": documents
    }


# ----------------------------------
# 6. Analysis node
# ----------------------------------

def analyze_documents(state: AnalysisInput):

    print("\n[Node 2] Analyzing documents...")

    question = state["question"]
    documents = state["retrieved_documents"]

    analysis = (
        f"Question: {question}\n"
        f"Relevant information: {' '.join(documents)}"
    )

    print("Analysis completed.")

    return {
        "analysis": analysis
    }


# ----------------------------------
# 7. Answer generation node
# ----------------------------------

class AnswerInput(TypedDict):
    analysis: str


class FinalAnswerState(TypedDict):
    answer: str


def generate_answer(state: AnswerInput):

    print("\n[Node 3] Generating answer...")

    answer = (
        "Based on the retrieved documents:\n"
        + state["analysis"]
    )

    return {
        "answer": answer
    }


# ----------------------------------
# 8. Build the graph
# ----------------------------------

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


# ----------------------------------
# 9. Execute the graph
# ----------------------------------

result = graph.invoke({
    "question": "What is LangGraph?"
})

print("\nFinal Output:")
print(result)
