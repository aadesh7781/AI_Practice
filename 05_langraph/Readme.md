# 05 — LangGraph

## Overview

This module focuses on learning **LangGraph**, a framework for building stateful, multi-step AI workflows and agents.

The goal is to understand how to build workflows using graphs, manage shared state, integrate LLMs, implement conditional execution, and maintain conversation history through checkpointing.

## Learning Objectives

- Understand LangGraph architecture and graph execution.
- Build workflows using nodes, edges, and shared state.
- Manage state updates using reducers.
- Implement conditional routing and cyclic workflows.
- Integrate LLMs into LangGraph.
- Build workflows with multiple LLM nodes.
- Understand checkpointing and conversation persistence.
- Inspect, replay, and fork graph execution.
- Manage conversation messages and advanced state schemas.

## Topics Covered

### 1. LangGraph Fundamentals
- Graph-based execution.
- Nodes and edges.
- State management.
- Graph compilation and invocation.

### 2. Building LangGraph Workflows
- Creating StateGraph workflows.
- State reducers.
- Parallel node execution.
- Conditional routing.
- Cycles and loops.
- Recursion limits.

### 3. LLM Integration
- Integrating Groq LLMs.
- Using LLMs inside graph nodes.
- Multiple LLM nodes.
- Conditional execution based on classification.

### 4. Checkpointing and Persistence
- InMemorySaver.
- SQLite checkpointing.
- Thread IDs.
- Conversation restoration.
- Inspecting graph state.
- Checkpoint history.
- Replay and fork.

### 5. Advanced State Management
- InputState.
- OverallState.
- OutputState.
- Separating internal state from external input and output.
- Message state management.
- HumanMessage and AIMessage.
- add_messages reducer.

## Learning Progress

| Module | Status |
|---|---|
| LangGraph Fundamentals | Completed |
| Building LangGraph Workflows | Completed |
| Advanced State Management | In Progress |
| Human-in-the-Loop | Upcoming |
| Advanced Persistence | Upcoming |
| Multi-Agent Systems | Upcoming |
| Advanced Agent Patterns | Upcoming |
| Practical Capstone | Upcoming |

## Key Concepts

| Concept | Purpose |
|---|---|
| StateGraph | Defines the graph workflow |
| Node | Executes a specific task |
| Edge | Connects graph nodes |
| Conditional Edge | Determines the next execution path |
| Reducer | Controls how state updates are combined |
| Checkpointer | Saves graph execution state |
| Thread ID | Identifies a graph execution thread |
| add_messages | Merges and updates conversation messages |

## Tech Stack

- Python
- LangGraph
- LangChain
- Groq API
- SQLite

## Learning Approach

This module follows a progressive, hands-on learning approach:

1. Understand the underlying concept.
2. Study a small implementation.
3. Run and inspect the output.
4. Understand the execution flow.
5. Apply the concept to practical AI agent workflows.

The focus is on understanding the engineering decisions behind LangGraph rather than simply learning its syntax.
