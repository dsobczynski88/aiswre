---
name: right-sizing-langchain-features
description: Designs production AI features built with LangChain and LangGraph (chains, RAG, tool-calling agents, graph workflows, memory, multi-agent systems) by sketching a full-featured version and a minimal version, comparing their failure modes, then recommending a justified middle ground. Use when the user asks to build, design, implement, or add a function, feature, chain, agent, tool, graph, node, retriever, or pipeline, or asks how to approach an LLM application implementation.
---

# Right-sizing LangChain / LangGraph features

Design by bracketing. First sketch the **full-featured** version, which covers every production concern that could apply. Then sketch the **minimal** version, which meets the letter of the requirements with framework defaults. Compare the two on the same axes, and recommend a **middle ground** where every added feature is justified by a failure mode it closes.

The two extremes are tools for thinking. The middle ground is what gets delivered.

## Workflow

```
- [ ] Step 0: Requirements and ambiguity
- [ ] Step 1: Full-featured sketch
- [ ] Step 2: Minimal sketch
- [ ] Step 3: Compare
- [ ] Step 4: Middle ground (+ deferred list)
```

### Step 0: Requirements and ambiguity

1. List each stated requirement as a numbered item.
2. Classify the application type, which decides what Step 1 draws from:
   - **chain**: a linear prompt, then a model, then a parser;
   - **RAG**: retrieval plus generation;
   - **agent**: the model chooses tools in a loop;
   - **graph workflow**: branching, looping, fan-out, or persistence;
   - **conversational**: multi-turn, with memory;
   - **multi-agent**: several agents or subgraphs coordinating.
3. Flag ambiguous terms, and give the reading each extreme would choose. Common ones:

| Term | Minimal reading | Full-featured reading |
|---|---|---|
| "confidence" | the LLM rates itself | a computed signal (retrieval score, validator, agreement) |
| "memory" / "remembers" | the message list within one session | persisted threads plus a long-term store across sessions |
| "agent" | a prebuilt ReAct-style loop | a custom graph with explicit control flow |
| "handles errors" | try/except around the call | retries, fallbacks, error state, alerting |
| "sources" / "citations" | a filename | doc, section and chunk IDs, validated against what was retrieved |
| "real-time" | fast enough | streaming tokens and events |

If an ambiguity changes the design materially, ask the user before continuing. Otherwise state the interpretation you chose.

### Step 1: Full-featured sketch

Read [concerns.md](concerns.md). Select every concern that applies to the application type. Sketch the design as bullets, or as short code when structure matters, and label each feature with the risk or requirement it addresses:

```
- Structured output (Pydantic) -- downstream code parses the result
- Retry + fallback model -- provider rate limits / outages
- Checkpointer + interrupt -- requirement 3: human approval
```

A feature you can't label is noise. Drop it.

### Step 2: Minimal sketch

Write the simplest thing that satisfies the letter of each requirement, using framework defaults:

- an LCEL chain, `prompt | llm | StrOutputParser()`;
- `vector_store.as_retriever()` with the default `k`;
- a prebuilt ReAct-style agent (`create_react_agent` / `create_agent`) with raw tools;
- a plain message list for history, with no checkpointer;
- free-text output, and no validation, retries or tracing beyond the defaults.

The minimal sketch has to actually work. It is a serious baseline, not a straw man.

### Step 3: Compare

Use one table with these axes:

| Axis | Full-featured | Minimal |
|---|---|---|
| Requirement coverage | | |
| Failure modes: bad or unanswerable input, tool errors, malformed output, loops, rate limits | | |
| Output consumer: human or code | | |
| Observability and testability | | |
| Latency and cost per call | | |
| Effort to extend | | |

Below the table, name **one concrete weakness of each**. Make it specific, for example "confidence is the model's own guess", not "less robust".

### Step 4: Middle ground

1. Start from the **minimal** structure.
2. Carry a feature over from Step 1 only if it closes a failure mode found in Step 3 **and** is cheap relative to that risk. Give each one a single-line justification.
3. List everything else under **Deferred until needed**. Each item names the trigger that would justify adding it:

```
Deferred until needed:
- Checkpointer -- when runs must survive restarts or need human approval
- Reranker -- when top-k precision is measured below target
- Section/chunk metadata -- when the corpus grows beyond one document
```

## Output format

Default response structure:

1. **Requirements and interpretation**: Step 0, kept brief.
2. **Full-featured**: a bullet summary, or a short sketch.
3. **Minimal**: a bullet summary, or a short sketch.
4. **Comparison**: the table, plus one weakness for each side.
5. **Recommended middle ground**: full, runnable code.
6. **Deferred until needed**: each item with its trigger.

Write the extremes out as full code only when the user asks, or when choosing between them is the actual question.

## General heuristics

- **Prefer computed signals to model self-assessment.** Scores, IDs and validators can be tested. A model's rating of itself cannot.
- **Keep raw intermediate data available** when later steps need it (`RunnablePassthrough.assign`, graph state fields). Don't flatten it to a string early.
- **Use structured output whenever code consumes the result.** Free text is for humans.
- **Build expensive resources once.** Models, embeddings, vector stores and compiled graphs belong in a constructor or at module level, not in each call.
- **Use deterministic code wherever judgement isn't needed.** Routing on a field, thresholding a score, and validating IDs are code. Reserve the LLM for judgement.
- **Fail soft and say so.** An explicit fallback ("not enough evidence") beats an answer that sounds confident but has no grounding.
- **Use LangGraph only when you need what it adds:** branching, loops, fan-out, persistence, or human-in-the-loop. A linear flow stays an LCEL chain.
- **Match complexity to the real scope.** One document versus a corpus, one user versus many, a demo versus a deployment.
- **Every parallel branch needs a reducer.** A state field written by fan-out nodes needs `Annotated[list, operator.add]`, or results will overwrite each other.

## When to skip this skill

- Trivial changes, one-liners and bug fixes.
- Pure refactors that don't change behavior.
- The user asks only for a quick or minimal version, or has already named the design. Build it directly and mention any serious failure mode in one line.

## Additional resources

- The catalog of production concerns, each with its minimal default, full-featured option and upgrade signal: [concerns.md](concerns.md)
- Worked examples of the three steps (RAG, tool-calling agent, graph workflow, conversational memory): [examples.md](examples.md)
