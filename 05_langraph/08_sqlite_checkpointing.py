
import operator
from typing import Annotated, TypedDict
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# SQLite database will be created in this folder.
DB_PATH = BASE_DIR / "sqlite_checkpoints.db"


# ==========================================
# 2. DEFINE GRAPH STATE
# ==========================================

class AgentState(TypedDict):

    # operator.add appends new messages to the existing list.
    # This preserves conversation history across graph executions.
    messages: Annotated[list[str], operator.add]


# ==========================================
# 3. CREATE CHATBOT NODE
# ==========================================

def chatbot(state: AgentState):

    print("\nExecuting chatbot node...")

    # Get the latest user message from the state.
    user_message = state["messages"][-1]

    # Generate a simple response for demonstration.
    assistant_message = (
        f"Assistant received: {user_message}"
    )

    # Return only the new assistant message.
    # The reducer appends it to the existing conversation.
    return {
        "messages": [assistant_message]
    }


# ==========================================
# 4. BUILD GRAPH
# ==========================================

builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# ==========================================
# 5. EXECUTE GRAPH WITH SQLITE CHECKPOINTER
# ==========================================

if __name__ == "__main__":

    # SqliteSaver stores graph checkpoints in a SQLite database.
    #
    # Unlike InMemorySaver, this database survives
    # application restarts.
    #
    # The context manager also ensures the database
    # connection is closed when the application exits.

    with SqliteSaver.from_conn_string(
        str(DB_PATH)
    ) as checkpointer:

        graph = builder.compile(
            checkpointer=checkpointer
        )

        # thread_id identifies this conversation.
        #
        # Reuse the same thread_id after restarting
        # the application to restore its previous state.

        config = {
            "configurable": {
                "thread_id": "conversation_102"
            },

            # Safety mechanism: limits graph execution steps.
            # This example has no cycles, but in cyclic agents
            # it helps prevent uncontrolled graph execution.
            "recursion_limit": 10
        }

        print("=" * 50)
        print("SQLITE CHECKPOINTING - LANGGRAPH")
        print("=" * 50)

        print("\nDatabase:", DB_PATH)
        print("Thread ID: conversation_101")
        print("\nType 'exit' to stop.")

        while True:

            user_message = input("\nYou: ").strip()

            if user_message.lower() in ["exit", "quit"]:
                print("\nConversation ended.")
                break

            if not user_message:
                continue

            try:

                # Invoke the graph with the new message.
                #
                # LangGraph restores the previous checkpoint
                # for this thread and applies the new input.

                result = graph.invoke(
                    {
                        "messages": [user_message]
                    },
                    config=config
                )

                print("\nAssistant:")
                print(result["messages"][-1])

                # Display the complete restored conversation.
                print("\n--- Conversation History ---")

                for message in result["messages"]:
                    print(message)

            except GraphRecursionError:

                print("Graph stopped: recursion limit reached.")

            except Exception as error:

                print(f"Execution failed: {error}")
