
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError


# ==========================================
# 1. DEFINE GRAPH STATE
# ==========================================

class AgentState(TypedDict):
    # operator.add appends new messages to the existing list
    # instead of replacing the previous conversation history.
    messages: Annotated[list[str], operator.add]


# ==========================================
# 2. CREATE CHATBOT NODE
# ==========================================

def chatbot(state: AgentState):

    print("\nExecuting chatbot node...")

    # Read the latest message from the conversation.
    previous_message = state["messages"][-1]

    # Generate a simple response for demonstration.
    new_message = f"Assistant received: {previous_message}"

    # Return only the new message.
    # The reducer appends it to the existing messages.
    return {
        "messages": [new_message]
    }


# ==========================================
# 3. BUILD GRAPH
# ==========================================

builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# ==========================================
# 4. INITIALIZE CHECKPOINTER
# ==========================================

# InMemorySaver stores graph checkpoints in RAM.
# It allows the graph to restore previous state
# while this Python application is running.
#
# IMPORTANT:
# This is not persistent across application restarts.

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# ==========================================
# 5. EXECUTE GRAPH
# ==========================================

if __name__ == "__main__":

    # thread_id uniquely identifies this conversation.
    # Reusing the same ID allows LangGraph to restore
    # the previous checkpoint.

    config = {
        "configurable": {
            "thread_id": "conversation_101"
        },

        # Safety limit on graph execution steps.
        # This graph has no cycles, but the setting
        # demonstrates how to configure the safeguard.
        "recursion_limit": 10
    }

    try:

        # --------------------------------------
        # FIRST INTERACTION
        # --------------------------------------

        result = graph.invoke(
            {
                "messages": [
                    "Hello, I am learning LangGraph."
                ]
            },
            config=config
        )

        print("\nFirst interaction:")
        for message in result["messages"]:
            print(message)


        # --------------------------------------
        # SECOND INTERACTION
        # --------------------------------------

        # Only the new user message is supplied.
        # LangGraph restores the previous checkpoint.
        # The reducer appends this message to history.

        result = graph.invoke(
            {
                "messages": [
                    "What were we learning?"
                ]
            },
            config=config
        )

        print("\nSecond interaction:")
        for message in result["messages"]:
            print(message)


    except GraphRecursionError:

        print("\nGraph stopped: recursion limit reached.")

    except Exception as error:

        print(f"\nExecution failed: {error}")
