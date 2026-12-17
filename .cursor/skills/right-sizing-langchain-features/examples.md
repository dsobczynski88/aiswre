# Worked examples

Four condensed walkthroughs, one per common application type. Each one follows the same five steps. Code is trimmed to the lines that differ between the tiers, and imports are shown only where they are not obvious.

## Contents

- Example 1: RAG document Q&A
- Example 2: Tool-calling agent
- Example 3: LangGraph multi-step workflow
- Example 4: Conversational memory

---

## Example 1: RAG document Q&A

**Requirements:** (1) take a document, (2) split and embed it, (3) allow multiple questions, (4) return answers with confidence scores.
**Type:** RAG.
**Ambiguity:** "confidence scores" could mean an LLM self-rating or a computed retrieval score.

**Full-featured:**
- metadata on every chunk: doc, section, and a stable `chunk_id`, for citations;
- a custom retriever that puts the similarity score in metadata, for confidence;
- `RunnableParallel(...).assign(...)`, which keeps the raw docs after the LLM call so they can be validated;
- structured output listing the cited chunk IDs, for machine-readable sources;
- citations checked against the retrieved IDs, to catch hallucinated sources;
- a threshold fallback ("no supporting evidence"), for unanswerable questions.

**Minimal:** a `DocumentQA` class with `split_documents`, then `Chroma`, then `as_retriever(k=3)`, then `prompt | llm | StrOutputParser()`. The prompt asks the model to prefix `[Confidence: high/medium/low]`.

| Axis | Full-featured | Minimal |
|---|---|---|
| Coverage | all four requirements, numeric confidence | all four requirements, label-only confidence |
| Unanswerable question | threshold fallback | the model may answer with "high" confidence |
| Output consumer | code (dict / Pydantic) | human (string; confidence must be parsed back out) |
| Complexity | high: `.assign`, ID validation, a threshold to tune | low |

**Weaknesses:**
- Full-featured: section and chunk metadata is overkill for one undivided document, and the threshold is arbitrary until tuned.
- Minimal: confidence is the model's own guess, and no sources are returned.

**Middle ground:** the minimal class, with a scored search plus sources:

```python
class DocumentQA:
    def __init__(self, document: str, source_name: str = "document"):
        chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50) \
            .split_documents([Document(page_content=document, metadata={"source": source_name})])
        self.vectorstore = Chroma.from_documents(chunks, embedding=embeddings)
        self.chain = prompt | llm | StrOutputParser()

    def ask(self, question: str, k: int = 3, min_score: float = 0.3) -> dict:
        results = self.vectorstore.similarity_search_with_relevance_scores(question, k=k)
        top = max((s for _, s in results), default=0.0)
        if top < min_score:
            return {"answer": "No supporting evidence in the document.",
                    "retrieval_confidence": top, "sources": []}
        context = "\n\n".join(d.page_content for d, _ in results)
        return {
            "answer": self.chain.invoke({"context": context, "question": question}),
            "retrieval_confidence": top,
            "sources": [d.metadata["source"] for d, _ in results],
        }
```

**Deferred until needed:**
- Section and `chunk_id` metadata: once there is more than one document, or citations are shown to users.
- Structured output with cited IDs: once code consumes which chunks were used.
- A reranker: once measured top-k precision is too low.

---

## Example 2: Tool-calling agent

**Requirements:** (1) an assistant that can look up weather and do arithmetic, (2) it answers in natural language, (3) it "handles errors".
**Type:** agent.
**Ambiguity:** "handles errors" could mean "doesn't crash" or "retries, falls back and alerts".

**Full-featured:**
- a custom `StateGraph` with an explicit tool node and routing, for full control;
- Pydantic `args_schema` on every tool, so the model passes valid arguments;
- per-tool retries with backoff, for a flaky weather API;
- a tool-call budget in state, plus a recursion limit, to prevent runaway loops;
- audit logging of every tool call;
- structured final output.

**Minimal:** a prebuilt ReAct-style agent (`create_react_agent(llm, [get_weather, add])`), invoked with a message list.

| Axis | Full-featured | Minimal |
|---|---|---|
| Tool raises | handled, and the model sees the error | the exception ends the run |
| Loops | bounded by budget and limit | the default recursion limit raises |
| Output consumer | code or human | human |
| Complexity | high: a custom graph to maintain | very low |

**Weaknesses:**
- Full-featured: it re-implements what the prebuilt agent already does, for a two-tool assistant.
- Minimal: one weather API timeout crashes the whole conversation.

**Middle ground:** keep the prebuilt agent. Return tool errors to the model, set an explicit limit, and retry the one flaky tool:

```python
from langgraph.prebuilt import create_react_agent, ToolNode
from langgraph.errors import GraphRecursionError

fetch_weather_with_retry = RunnableLambda(fetch_weather).with_retry(stop_after_attempt=3)

@tool
def get_weather(city: str) -> str:
    """Current weather for a city."""
    return fetch_weather_with_retry.invoke(city)

tools = ToolNode([get_weather, add], handle_tool_errors=True)
agent = create_react_agent(llm, tools)

def ask(question: str) -> str:
    try:
        result = agent.invoke({"messages": [("user", question)]}, {"recursion_limit": 10})
        return result["messages"][-1].content
    except GraphRecursionError:
        return "I couldn't complete that request in a reasonable number of steps."
```

**Deferred until needed:**
- A custom graph: once there are approval steps or per-tool policies.
- `args_schema` models: once the model passes malformed arguments.
- Audit logging: once tools have side effects.

---

## Example 3: LangGraph multi-step workflow

**Requirements:** (1) classify incoming support tickets as billing, technical or other, (2) draft a reply using the right instructions for each category, (3) don't send anything that's missing an order ID for billing.
**Type:** graph workflow.
**Ambiguity:** "don't send" could mean the code blocks the send, or a human reviews it.

**Full-featured:**
- a `StateGraph` with a classify node and conditional edges to per-category drafting nodes, one for each category;
- `Send` fan-out when a ticket has several issues;
- reducers on the fan-in fields;
- a checkpointer plus `interrupt` before sending, for human review;
- LangSmith tags per category, to measure quality per category.

**Minimal:** one LCEL chain whose single prompt says "classify, then write a reply, and mention if an order ID is missing".

| Axis | Full-featured | Minimal |
|---|---|---|
| Requirement 3 | enforced (code, or a human gate) | requested of the model and not enforced |
| Per-category prompts | yes | one prompt tries to cover everything |
| Testability | each node can be tested separately | only end to end |
| Complexity | high: persistence and resume plumbing | very low |

**Weaknesses:**
- Full-featured: a human gate and fan-out for a requirement that a regex can enforce.
- Minimal: the "missing order ID" rule depends on the model remembering it.

**Middle ground:** a small graph. Classification uses structured output, routing is a conditional edge, and the order-ID rule is a deterministic node:

```python
class Ticket(TypedDict):
    text: str
    category: str
    draft: str
    blocked_reason: str | None

class Classification(BaseModel):
    category: Literal["billing", "technical", "other"]

def classify(s: Ticket):
    return {"category": llm.with_structured_output(Classification).invoke(s["text"]).category}

def check_order_id(s: Ticket):
    ok = s["category"] != "billing" or re.search(r"\bORD-\d+\b", s["text"])
    return {"blocked_reason": None if ok else "Billing ticket without an order ID"}

g = StateGraph(Ticket)
g.add_node("classify", classify)
g.add_node("check", check_order_id)
g.add_node("draft", draft_reply)  # picks the prompt by s["category"]
g.add_edge(START, "classify")
g.add_edge("classify", "check")
g.add_conditional_edges("check", lambda s: END if s["blocked_reason"] else "draft")
g.add_edge("draft", END)
app = g.compile()
```

**Deferred until needed:**
- A checkpointer plus `interrupt`: once a human must approve before sending.
- `Send` fan-out: once tickets regularly contain several issues.

---

## Example 4: Conversational memory

**Requirements:** (1) a chatbot that "remembers" what the user said, (2) it is used by several users.
**Type:** conversational.
**Ambiguity:** "remembers" could mean within a conversation or across conversations.

**Full-featured:**
- a durable checkpointer (Postgres) keyed by `thread_id`;
- a long-term store namespaced by user, holding extracted facts;
- a memory-extraction node after each turn;
- rolling summarization of old turns;
- PII redaction before persisting.

**Minimal:** the caller keeps a Python list of messages and passes the whole list on every call.

| Axis | Full-featured | Minimal |
|---|---|---|
| Within-session memory | yes | yes, until the process restarts |
| Across sessions | yes | no |
| Several users | isolated by `thread_id` and namespace | the caller must keep lists separate |
| Context growth | summarized | unbounded; eventually overflows or gets expensive |

**Weaknesses:**
- Full-featured: a fact-extraction pipeline and a database before anyone has asked for memory across sessions.
- Minimal: history grows without bound, and isolating users is left to the caller.

**Middle ground:** a checkpointer with one thread per conversation, and trimming:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import trim_messages

trimmer = trim_messages(max_tokens=4000, strategy="last", token_counter=llm,
                        include_system=True, start_on="human")

def chat(state: MessagesState):
    return {"messages": [llm.invoke(trimmer.invoke(state["messages"]))]}

g = StateGraph(MessagesState)
g.add_node("chat", chat)
g.add_edge(START, "chat")
g.add_edge("chat", END)
app = g.compile(checkpointer=MemorySaver())

app.invoke({"messages": [("user", "Hi, I'm Dana")]},
           {"configurable": {"thread_id": f"{user_id}:{conversation_id}"}})
```

**Deferred until needed:**
- A durable checkpointer: once conversations must survive restarts or deploys.
- A long-term store plus extraction: once users expect memory across conversations.
- Summarization instead of trimming: once important early context is being lost.
