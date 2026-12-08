
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


# 1. Define graph state
class AgentState(TypedDict):
    query: str
    processed_query: str
    answer: str


# 2. First node
def process_query(state: AgentState):
    print("\nProcessing query...")

    return {
        "processed_query": state["query"].strip().lower()
    }


# 3. Second node
def generate_answer(state: AgentState):
    print("Generating answer...")

    return {
        "answer": f"Answer based on: {state['processed_query']}"
    }


# 4. Build graph
builder = StateGraph(AgentState)

builder.add_node("process_query", process_query)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "process_query")
builder.add_edge("process_query", "generate_answer")
builder.add_edge("generate_answer", END)


# 5. Compile with checkpointing
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {
    "configurable": {
        "thread_id": "time_travel_101"
    }
}


# 6. Original execution
original_result = graph.invoke(
    {
        "query": "What is RAG?",
        "processed_query": "",
        "answer": ""
    },
    config=config
)

print("\nOriginal result:")
print(original_result)


# 7. Inspect checkpoint history
history = list(graph.get_state_history(config))

print("\nCheckpoint history:")

for index, snapshot in enumerate(history):
    print(
        f"Checkpoint {index}:",
        "Next:", snapshot.next,
        "| Values:", snapshot.values
    )


# 8. Find checkpoint after process_query
checkpoint = next(
    snapshot
    for snapshot in history
    if "generate_answer" in snapshot.next
)


# 9. REPLAY: Re-execute from the same checkpoint
print("\n--- REPLAY ---")

replay_result = graph.invoke(
    None,
    config=checkpoint.config
)

print("Replay result:", replay_result)


# 10. FORK: Modify state at the same checkpoint
print("\n--- FORK ---")

fork_config = graph.update_state(
    checkpoint.config,
    {
        "query": "Explain RAG with an example.",
        "processed_query": "explain rag with an example"
    }
)

fork_result = graph.invoke(
    None,
    config=fork_config
)

print("Fork result:", fork_result)


# 11. Inspect original thread again
print("\nOriginal latest state:")
print(graph.get_state(config).values)

print("\nForked latest state:")
print(graph.get_state(fork_config).values)
