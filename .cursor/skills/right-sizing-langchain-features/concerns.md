# Production concerns catalog

Each row gives three things: the **minimal** default, the **full-featured** option, and the **upgrade signal** that justifies moving from one to the other. In Step 1, use every row that applies to the application type. In Step 4, carry a row over only when its upgrade signal is present.

API names are written as concepts, with the current LangChain or LangGraph name in parentheses. If an API has since been renamed, use its current equivalent.

## Contents

- Inputs and validation
- Prompting
- Output handling
- Retrieval (RAG)
- Tools and agents
- Graph design (LangGraph)
- State and memory
- Human-in-the-loop
- Reliability
- Streaming and async
- Observability and evaluation
- Security and safety
- Deployment and configuration

## Inputs and validation

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Input shape | a bare string | Pydantic input model | several fields, or called by other code or an API |
| Empty or oversized input | none | length checks, token budget, truncation | user-supplied input; long documents |
| Input normalization | none | strip, dedupe, language detection | noisy sources; multilingual users |

## Prompting

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Template | inline `ChatPromptTemplate.from_template` | versioned prompt files or a prompt hub, version logged with each run | more than one person edits prompts; you need to reproduce old results |
| Examples | none | few-shot (static, or selected by similarity) | the output format or judgement is inconsistent across runs |
| System instructions | one string | separate role, constraints and output-contract sections | the prompt has grown past about a screen, or behavior drifts |

## Output handling

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Output type | `StrOutputParser` | structured output (`with_structured_output(Model)`) | code reads any field of the result |
| Parse failure | crash | retry on parse error, or a repair parser, or a default value | structured output is used with weaker models or long outputs |
| Post-validation | none | deterministic checks (IDs exist, values in range, quotes verbatim) | the model's claims are acted on, or shown as fact |

## Retrieval (RAG)

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Chunking | `RecursiveCharacterTextSplitter` defaults | structure-aware splitting (headers, code), tuned size and overlap | answers miss context that is split across chunks |
| Provenance | `source` metadata | doc / section / stable `chunk_id`, deterministic across re-ingest | citations shown to users, or more than one document |
| Scores | `as_retriever()` (no scores) | `similarity_search_with_relevance_scores`, score in metadata, threshold | you need confidence, a fallback, or to filter out irrelevant chunks |
| Ranking | top-k by similarity | reranker (cross-encoder or LLM) | measured top-k precision is too low |
| Context size | the chunk alone | parent-document retrieval; small-to-big | chunks are precise but too short to answer from |
| Query handling | the raw query | rewrite, multi-query, HyDE | users' wording differs from the documents' |
| Search type | dense only | hybrid (BM25 + dense) | IDs, codes or exact terms matter |

## Tools and agents

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Agent loop | a prebuilt ReAct-style agent (`create_react_agent` / `create_agent`) | a custom `StateGraph` with explicit tool node and routing | you need custom control flow, approval steps or per-tool policies |
| Tool schemas | `@tool` built from the docstring | Pydantic `args_schema` with field descriptions and constraints | the model passes wrong or malformed arguments |
| Tool errors | an exception ends the run | the tool returns an error message to the model; retries for transient failures | tools call flaky external services |
| Loop limits | the default recursion limit | an explicit `recursion_limit`, plus a tool-call budget in state | runs that loop forever, or cost spikes |
| Tool-call validation | none | a check before execution (allowlist, argument sanity) | tools with side effects (writes, payments, emails) |
| Final answer | the last message as text | a structured final response | callers need fields, not prose |

## Graph design (LangGraph)

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Use a graph at all | an LCEL chain | `StateGraph` | branching, loops, fan-out, persistence or human-in-the-loop |
| State | `TypedDict` with plain fields | reducers on fan-in fields (`Annotated[list, operator.add]`, `add_messages`) | parallel nodes write the same field |
| Parallelism | sequential edges | `Send` fan-out per item, plus a join node | independent per-item work (per document, per requirement, per spec) |
| Routing | fixed edges | conditional edges driven by deterministic state checks | input type decides the path; skip on invalid input |
| Modularity | one graph | subgraphs for reusable pipelines | the same pipeline is embedded in several graphs |
| Skipping | none | a validation-gate node that routes to END on missing inputs | upstream data can be incomplete |

## State and memory

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Short-term memory | a message list passed in | checkpointer (`MemorySaver` for development, a durable saver such as Postgres for production) keyed by `thread_id` | multi-turn chat, resumable runs |
| History growth | unbounded | trimming (`trim_messages`) or rolling summarization | conversations exceed the context window or cost budget |
| Long-term memory | none | a store (`BaseStore`) namespaced by user | facts must persist across threads or sessions |
| Thread scoping | one global thread | a `thread_id` per conversation or job, never shared | more than one user, or concurrent runs |

## Human-in-the-loop

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Approval | none | `interrupt` before sensitive nodes, resumed with `Command(resume=...)` | irreversible actions; regulated outputs |
| Editing state | none | a human edits state and the graph resumes | reviewers correct intermediate results |

Requires a checkpointer.

## Reliability

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Transient failures | none | `.with_retry()` with backoff | rate limits, network errors |
| Provider outage | none | `.with_fallbacks([backup_llm])` | uptime requirements |
| Timeouts | the client default | an explicit per-call timeout | user-facing latency targets |
| Rate limiting | none | client-side RPM/TPM limiter; a semaphore on fan-out | batch jobs; shared API keys |
| Caching | none | LLM cache, or a per-node result cache keyed by prompt version | repeated identical calls; expensive reruns |
| Partial failure | the whole batch fails | per-item error capture; the job continues | batch processing of many items |

## Streaming and async

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Response delivery | `invoke` | `stream` / `astream_events` for tokens and node progress | interactive UI; long generations |
| Concurrency | sync calls | `ainvoke`, `abatch`, `asyncio.gather` | a web server, or many items in one request |
| Batching | a loop | `.batch()` with `max_concurrency` | offline processing of many inputs |

## Observability and evaluation

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Tracing | print statements | LangSmith tracing with run names, tags and metadata | anything beyond a local demo |
| Cost tracking | none | per-call token and cost records | budgets; model comparisons |
| Evaluation | manual spot checks | a gold dataset plus evaluators (accuracy, groundedness), run on prompt or model changes | prompt or model changes go to users |
| Run artifacts | none | inputs, outputs and config written per run | audits; reproducing a bad answer |

## Security and safety

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Prompt injection | none | treat retrieved and tool content as data (delimiters, instructions to ignore embedded commands), restrict tool scope | untrusted documents, web content or user uploads |
| PII and secrets | none | redaction before logging and tracing; secrets only from env or a vault | user data in prompts; shared traces |
| Tool permissions | all tools available | least-privilege tool set per role or step | tools with side effects |
| Output safety | none | moderation or policy check on output | public-facing output |

## Deployment and configuration

| Concern | Minimal | Full-featured | Upgrade signal |
|---|---|---|---|
| Configuration | hardcoded model and parameters | a settings object from env (`pydantic-settings`) | more than one environment |
| Per-run options | function arguments | `RunnableConfig` / `configurable` fields (model, prompt set, thread) | the same chain serves different callers |
| Model swapping | one fixed model | `init_chat_model` with a configurable model; a per-model parameter allowlist | cost/quality tradeoffs; provider migration |
| Serving | a script | FastAPI / LangGraph Platform, with background jobs for long runs | runs exceed HTTP timeouts; many users |
