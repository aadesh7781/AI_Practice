
import sys
import sqlite3
import importlib.util

from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")


# ==========================================
# 2. IMPORT EXISTING MEMORY IMPLEMENTATIONS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


def load_module(module_name, filename):

    file_path = BASE_DIR / filename

    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {filename}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


structured_memory_module = load_module(
    "structured_memory",
    "05_agent_memory.py"
)

semantic_memory_module = load_module(
    "semantic_memory",
    "06_semantic_memory.py"
)


# Reuse existing functions and class

initialize_database = structured_memory_module.initialize_database
save_memory = structured_memory_module.save_memory
get_memories = structured_memory_module.get_memories

SemanticMemory = semantic_memory_module.SemanticMemory


# ==========================================
# 3. INITIALIZE MEMORY SYSTEMS
# ==========================================

initialize_database()

semantic_memory = SemanticMemory()


# ==========================================
# 4. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ==========================================
# 5. STRUCTURED MEMORY EXTRACTION
# ==========================================

class Memory(BaseModel):

    key: str = Field(
        description="Category of the user's information"
    )

    value: str = Field(
        description="The actual information to remember"
    )


class MemoryExtraction(BaseModel):

    memories: list[Memory] = Field(
        description="Useful long-term information extracted from the message"
    )


structured_llm = llm.with_structured_output(
    MemoryExtraction,
    method="json_schema",
    strict=True
)


def extract_memories(user_message):

    prompt = f"""
    Extract useful long-term information from the user's message.

    Store information such as:
    - Ongoing projects
    - Technical skills and preferences
    - Learning goals
    - Stable user preferences

    Do not store:
    - Greetings
    - Temporary questions
    - Random conversations
    - Short-lived information

    Do not invent or infer information.

    If there is no useful long-term information,
    return an empty memories list.

    User message:
    {user_message}
    """

    result = structured_llm.invoke(prompt)

    return result.memories


# ==========================================
# 6. SAVE AND UPDATE LONG-TERM MEMORIES
# ==========================================

def store_long_term_memories(user_id, extracted_memories):

    existing_memories = dict(
        get_memories(user_id)
    )

    for memory in extracted_memories:

        key = memory.key
        value = memory.value

        old_value = existing_memories.get(key)

        # Avoid storing unchanged information

        if old_value == value:
            continue

        # Save structured memory in SQLite

        save_memory(
            user_id=user_id,
            key=key,
            value=value
        )

        semantic_text = f"{key}: {value}"

        # Find an existing semantic memory
        # belonging to this user and category.

        existing_record = next(
            (
                record
                for record in getattr(
                    semantic_memory,
                    "metadata",
                    []
                )
                if record.get("user_id") == user_id
                and record.get("category") == key
            ),
            None
        )

        if existing_record:

            semantic_memory.update_memory(
                user_id=user_id,
                memory_id=existing_record["memory_id"],
                new_text=semantic_text,
                new_category=key
            )

        else:

            semantic_memory.add_memory(
                user_id=user_id,
                text=semantic_text,
                category=key
            )

        print(f"Memory saved: {key} = {value}")


# ==========================================
# 7. CONVERSATION HISTORY DATABASE
# ==========================================

CONVERSATION_DB = BASE_DIR / "conversation_history.db"

MAX_HISTORY_MESSAGES = 10


def initialize_conversation_database():

    with sqlite3.connect(CONVERSATION_DB) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT NOT NULL,

                session_id TEXT NOT NULL,

                role TEXT NOT NULL,

                content TEXT NOT NULL,

                created_at TEXT NOT NULL
            )
        """)


def save_conversation_message(
    user_id,
    session_id,
    role,
    content
):

    with sqlite3.connect(CONVERSATION_DB) as connection:

        connection.execute(
            """
            INSERT INTO conversation_messages
            (user_id, session_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_id,
                session_id,
                role,
                content,
                datetime.now(timezone.utc).isoformat()
            )
        )


def load_conversation_history(user_id, session_id):

    with sqlite3.connect(CONVERSATION_DB) as connection:

        rows = connection.execute(
            """
            SELECT role, content
            FROM conversation_messages
            WHERE user_id = ?
            AND session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (
                user_id,
                session_id,
                MAX_HISTORY_MESSAGES
            )
        ).fetchall()

    # Reverse because SQL returned newest messages first.

    rows.reverse()

    history = []

    for role, content in rows:

        if role == "user":

            history.append(
                HumanMessage(content=content)
            )

        elif role == "assistant":

            history.append(
                AIMessage(content=content)
            )

    return history


# ==========================================
# 8. COMBINE STRUCTURED AND SEMANTIC MEMORY
# ==========================================

def retrieve_all_memories(user_id, query):

    context = ""

    # Retrieve exact structured memories from SQLite.

    structured_memories = get_memories(user_id)

    context += "STRUCTURED MEMORIES:\n"

    for key, value in structured_memories:

        context += f"- {key}: {value}\n"

    # Retrieve semantically relevant memories from FAISS.

    semantic_memories = semantic_memory.search_memories(
        user_id=user_id,
        query=query,
        top_k=3
    )

    context += "\nSEMANTIC MEMORIES:\n"

    for memory in semantic_memories:

        context += f"- {memory['text']}\n"

    return context


# ==========================================
# 9. MEMORY-ENABLED AGENT
# ==========================================

def chat(user_id, session_id, user_message):

    print("\nExtracting useful memories...")

    # Step 1: Extract long-term information.

    extracted_memories = extract_memories(
        user_message
    )

    # Step 2: Save extracted memories.

    store_long_term_memories(
        user_id,
        extracted_memories
    )

    # Step 3: Retrieve relevant long-term memories.

    memory_context = retrieve_all_memories(
        user_id,
        user_message
    )

    # Step 4: Load recent conversation history.

    conversation_history = load_conversation_history(
        user_id,
        session_id
    )

    # Step 5: Prepare the LLM prompt.

    system_prompt = f"""
    You are a helpful personal AI assistant.

    Use the following long-term memories and conversation
    history to answer the user's question.

    Only use memories when they are relevant.

    Do not invent personal information.

    If the available context does not contain the answer,
    clearly say that you do not know.

    LONG-TERM MEMORY:

    {memory_context}
    """

    messages = [
        SystemMessage(content=system_prompt)
    ]

    messages.extend(conversation_history)

    messages.append(
        HumanMessage(content=user_message)
    )

    # Step 6: Generate the answer.

    response = llm.invoke(messages)

    assistant_response = response.content

    # Step 7: Persist both messages.

    save_conversation_message(
        user_id,
        session_id,
        "user",
        user_message
    )

    save_conversation_message(
        user_id,
        session_id,
        "assistant",
        assistant_response
    )

    return assistant_response


# ==========================================
# 10. APPLICATION ENTRY POINT
# ==========================================

def main():

    initialize_conversation_database()

    print("=" * 50)
    print("MEMORY-ENABLED AI AGENT")
    print("=" * 50)

    user_id = input(
        "\nEnter User ID (default: user_101): "
    ).strip() or "user_101"

    session_id = input(
        "Enter Session ID (default: session_001): "
    ).strip() or "session_001"

    print("\nAgent ready!")
    print("Type 'exit' to stop.")
    print("-" * 50)

    while True:

        user_message = input("\nYou: ").strip()

        if user_message.lower() in ["exit", "quit"]:

            print("\nAgent stopped.")

            break

        if not user_message:

            continue

        try:

            response = chat(
                user_id=user_id,
                session_id=session_id,
                user_message=user_message
            )

            print("\nAssistant:", response)

        except Exception as error:

            print("\nError:", error)


if __name__ == "__main__":

    main()
