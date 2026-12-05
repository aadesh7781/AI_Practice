
from typing import TypedDict, Annotated

from pydantic import BaseModel, Field, ValidationError

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# 1. Pydantic: Validate external input

class UserInput(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=2, gt=0, le=3)


# 2. Input schema

class InputState(TypedDict):
    question: str
    top_k: int


# 3. Private state

class PrivateState(TypedDict):
    retrieved_documents: list[str]


class AnalysisInput(InputState, PrivateState):
    pass


# 4. Overall graph state

class OverallState(TypedDict):
    question: str
    top_k: int
    analysis: str
    answer: str
    status: str

    # Maintains conversation messages
    messages: Annotated[list[AnyMessage], add_messages]


# 5. Output schema

class OutputState(TypedDict):
    answer: str


# 6. Knowledge base

KNOWLEDGE_BASE = [
    "LangGraph builds stateful AI workflows.",
    "LangGraph uses nodes and edges to control execution.",
    "LangGraph supports checkpointing and persistence."
]


# 7. Retrieval node

def retrieve_documents(state: InputState):

    print("\n[1] Retrieving documents...")

    documents = KNOWLEDGE_BASE[:state["top_k"]]

    return {
        "retrieved_documents": documents,
        "messages": [
            HumanMessage(content=state["question"])
        ],
        "status": "retrieved"
    }


# 8. Analysis node

def analyze_documents(state: AnalysisInput):

    print("[2] Analyzing documents...")

    documents = state["retrieved_documents"]

    analysis = " ".join(documents)

    return {
        "analysis": analysis,
        "status": "analyzed"
    }


# 9. Answer generation node

class GenerateInput(TypedDict):
    analysis: str


def generate_answer(state: GenerateInput):

    print("[3] Generating answer...")

    answer = (
        "Based on the retrieved information:\n"
        + state["analysis"]
    )

    return {
        "answer": answer,
        "messages": [
            AIMessage(content=answer)
        ],
        "status": "completed"
    }


# 10. Build LangGraph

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



# 11. Validate and execute


def run_agent(raw_input: dict):

    try:
        validated = UserInput.model_validate(raw_input)

        graph_input = validated.model_dump()

        result = graph.invoke(graph_input)

        print("\nFinal Output:")
        print(result)

    except ValidationError as error:
        print("\nInput Validation Failed:")
        print(error)


# 12. Run the agent

if __name__ == "__main__":

    run_agent({
        "question": "What is LangGraph?",
        "top_k": 2
    })
