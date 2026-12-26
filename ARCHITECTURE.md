# System Architecture — Corrective RAG (CRAG) Agent

This document illustrates the LangGraph state machine, conditional routing, memory persistence, and vector database flow for the Week 6 production deliverable.

## LangGraph State Machine & Vector DB Flow

```mermaid
flowchart TD
    Start([User Query + thread_id]) --> API[FastAPI Layer<br/>POST /api/chat or /api/chat/stream]
    API --> Guard{Input Guardrails<br/>Empty / Length / Prompt Injection?}
    
    Guard -- Blocked --> BlockResp([Return 422 or blocked:injection])
    Guard -- Allowed --> LoadMem[(SQLite Checkpointer<br/>data/agent_memory.db)]
    
    LoadMem --> CheckHist{Conversation History Exists?}
    CheckHist -- Yes --> Context[contextualize_node<br/>Rewrite follow-up into standalone query]
    CheckHist -- No --> Retrieve[retrieve_node<br/>Embed query & search ChromaDB top-5]
    Context --> Retrieve
    
    Retrieve <--> Chroma[(ChromaDB Vector Store<br/>wiki_chunks: 40,825 chunks<br/>all-MiniLM-L6-v2)]
    Retrieve --> Grade[grade_documents_node<br/>LLM JSON grader / fallback cutoff <= 0.47]
    
    Grade --> Route{route_after_grading}
    
    Route -- "Relevant chunks found" --> Generate[generate_node<br/>Stream grounded answer from passages]
    Route -- "None relevant & attempt < 3" --> Rewrite[rewrite_query_node<br/>Improve query using history & tried queries]
    Route -- "None relevant & attempt == 3" --> Fallback[fallback_node<br/>Honest 'could not find' response]
    
    Rewrite --> Retrieve
    
    Generate --> SaveMem[(Save State to SQLite)]
    Fallback --> SaveMem
    SaveMem --> End([Streamed SSE / JSON Response])
```

## Key Components

* **AgentState (`TypedDict`)**: Tracks `messages`, `tool_logs`, `question`, `query`, `queries_tried`, `documents`, `relevant_documents`, `iteration`, `answer`, and `fallback`.
* **Self-Correction Loop**: If `grade_documents_node` finds no relevant passages, `route_after_grading` triggers `rewrite_query_node` up to 3 attempts (protected by LangGraph's `recursion_limit`) before safely routing to `fallback_node`.
* **Live Custom Events**: Every node emits `status`, `retrieved`, `timing`, and `token` events consumed by the FastAPI SSE stream and evaluation harness.
