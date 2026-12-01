
import os

from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")


# ==========================================
# 2. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# 3. DEFINE GRAPH STATE
# ==========================================

class AgentState(TypedDict):
    query: str
    category: str
    answer: str


# ==========================================
# 4. CLASSIFIER NODE
# ==========================================

def classify_query(state: AgentState):

    query = state["query"].lower()

    technical_keywords = [
        "python",
        "programming",
        "machine learning",
        "artificial intelligence",
        "ai",
        "rag",
        "database",
        "langgraph",
        "langchain",
        "api",
        "code",
        "program"
    ]

    if any(keyword in query for keyword in technical_keywords):
        category = "technical"

    else:
        category = "general"

    print(f"\nQuery category: {category}")

    return {
        "category": category
    }


# ==========================================
# 5. TECHNICAL LLM NODE
# ==========================================

def technical_llm(state: AgentState):

    print("Executing Technical LLM...")

    messages = [
        SystemMessage(
            content=(
                "You are a technical AI assistant. "
                "Answer questions about programming, "
                "AI, machine learning and software engineering. "
                "Explain concepts clearly with examples."
            )
        ),
        HumanMessage(content=state["query"])
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content
    }


# ==========================================
# 6. GENERAL LLM NODE
# ==========================================

def general_llm(state: AgentState):

    print("Executing General LLM...")

    messages = [
        SystemMessage(
            content=(
                "You are a helpful general-purpose assistant. "
                "Answer general knowledge and everyday questions "
                "clearly and concisely."
            )
        ),
        HumanMessage(content=state["query"])
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content
    }


# ==========================================
# 7. CONDITIONAL ROUTING FUNCTION
# ==========================================

def route_query(state: AgentState):

    if state["category"] == "technical":
        return "technical"

    return "general"


# ==========================================
# 8. BUILD GRAPH
# ==========================================

builder = StateGraph(AgentState)

builder.add_node("classifier", classify_query)

builder.add_node("technical_llm", technical_llm)

builder.add_node("general_llm", general_llm)


# Define execution flow

builder.add_edge(START, "classifier")

builder.add_conditional_edges(
    "classifier",
    route_query,
    {
        "technical": "technical_llm",
        "general": "general_llm"
    }
)

builder.add_edge("technical_llm", END)

builder.add_edge("general_llm", END)


# Compile graph

graph = builder.compile()


# ==========================================
# 9. EXECUTE GRAPH
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("MULTIPLE LLM NODES - LANGGRAPH")
    print("=" * 50)

    query = input("\nEnter your question: ")

    initial_state = {
        "query": query,
        "category": "",
        "answer": ""
    }

    try:

        result = graph.invoke(
            initial_state,
            config={
                # Safety limit on graph execution steps.
                # This workflow has no cycles, so it should not
                # normally reach this limit.
                # In cyclic agents, it helps prevent uncontrolled loops.
                "recursion_limit": 10
            }
        )

        print("\nFinal Answer:")
        print(result["answer"])

    except GraphRecursionError:

        print("Graph stopped: recursion limit reached.")

    except Exception as error:

        print(f"Execution failed: {error}")
