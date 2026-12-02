
from typing import TypedDict, Annotated

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage
)

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver


# Define the graph's state
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# A simple chatbot node
def chatbot(state: AgentState):

    # Read the latest user message
    user_message = state["messages"][-1].content

    # Generate a simple response
    response = AIMessage(
        content=f"You asked: {user_message}"
    )

    # Return only the new assistant message
    return {"messages": [response]}


# Build the graph
builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# Enable in-memory checkpointing
checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


# Keep the same thread ID across turns
config = {
    "configurable": {
        "thread_id": "conversation_101"
    }
}


# First conversation turn
result = graph.invoke(
    {
        "messages": [
            HumanMessage(content="What is LangGraph?")
        ]
    },
    config=config
)

print("\nAfter Turn 1:")
for message in result["messages"]:
    print(type(message).__name__, ":", message.content)


# Second conversation turn
result = graph.invoke(
    {
        "messages": [
            HumanMessage(content="Why do we use state?")
        ]
    },
    config=config
)

print("\nAfter Turn 2:")
for message in result["messages"]:
    print(type(message).__name__, ":", message.content)
