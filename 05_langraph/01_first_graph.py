from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    query: str
    context: str
    answer: str

def retrieve_context(state: AgentState):
    print("Retrieving context...")

    return {
        "context": f"Information related to: {state['query']}"
    }

def generate_answer(state: AgentState):
    print("Generating answer...")

    return {
        "answer": f"Based on the context: {state['context']}"
    }


graph_builder = StateGraph(AgentState)

graph_builder.add_node("retrieve_context", retrieve_context)
graph_builder.add_node("generate_answer", generate_answer)

graph_builder.add_edge(START, "retrieve_context")
graph_builder.add_edge("retrieve_context", "generate_answer")
graph_builder.add_edge("generate_answer", END)

graph = graph_builder.compile()

initial_state = {
    "query": "What is RAG?",
    "context": "",
    "answer": ""
}

result = graph.invoke(initial_state)

print("\nFinal Result:")
print(result)