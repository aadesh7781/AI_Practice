
from typing import TypedDict
from pydantic import BaseModel, Field, ValidationError

from langgraph.graph import StateGraph, START, END


# ---------------------------------
# 1. External input validation
# ---------------------------------

class UserInput(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=2, gt=0, le=5)


# ---------------------------------
# 2. Internal graph state
# ---------------------------------

class AgentState(TypedDict):
    question: str
    top_k: int
    documents: list[str]
    answer: str


# ---------------------------------
# 3. Knowledge base
# ---------------------------------

KNOWLEDGE_BASE = [
    "LangGraph is a framework for building stateful AI workflows.",
    "LangGraph uses nodes and edges to control execution.",
    "LangGraph supports conditional routing and cycles.",
    "LangGraph provides checkpointing to preserve graph state.",
    "Reducers control how state updates are combined."
]


# ---------------------------------
# 4. Retrieval node
# ---------------------------------

def retrieve_documents(state: AgentState):

    print("\nRetrieving documents...")

    documents = KNOWLEDGE_BASE[:state["top_k"]]

    return {
        "documents": documents
    }


# ---------------------------------
# 5. Answer generation node
# ---------------------------------

def generate_answer(state: AgentState):

    print("Generating answer...")

    context = "\n".join(state["documents"])

    answer = (
        f"Question: {state['question']}\n\n"
        f"Based on the retrieved information:\n{context}"
    )

    return {
        "answer": answer
    }


# ---------------------------------
# 6. Build LangGraph
# ---------------------------------

builder = StateGraph(AgentState)

builder.add_node("retrieve", retrieve_documents)
builder.add_node("generate", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()


# ---------------------------------
# 7. Validate input and run graph
# ---------------------------------

def run_agent(raw_input: dict):

    try:
        # Validate incoming data using Pydantic
        validated_input = UserInput.model_validate(raw_input)

        # Convert validated model into a dictionary
        graph_input = validated_input.model_dump()

        # Execute LangGraph
        result = graph.invoke({
            **graph_input,
            "documents": [],
            "answer": ""
        })

        print("\nFinal Answer:")
        print(result["answer"])

    except ValidationError as error:
        print("\nInvalid Input:")
        print(error)


# ---------------------------------
# 8. Test the workflow
# ---------------------------------

run_agent({
    "question": "What is LangGraph?",
    "top_k": 2
})
