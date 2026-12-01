from typing import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()


class AgentState(TypedDict):
    query: str
    answer: str


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

def llm_node(state: AgentState):

    response = llm.invoke(state["query"])

    return {
        "answer": response.content
    }



builder = StateGraph(AgentState)

builder.add_node("llm_node", llm_node)

builder.add_edge(START, "llm_node")
builder.add_edge("llm_node", END)

graph = builder.compile()

result = graph.invoke(
    {
        "query": "Explain how Retrieval-Augmented Generation works.",
        "answer": ""
    },
    config={
        # Safety limit on graph execution steps.
        # This graph has no cycle, but keeping the configuration
        # here demonstrates how to apply it consistently.
        "recursion_limit": 10
    }
)

print("\nLLM Response:")
print(result["answer"])