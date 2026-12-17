# FinSight Financial Intelligence Agents

## Architecture

This module uses LangGraph `StateGraph` to route a user's question to the existing document RAG, guarded Text-to-SQL and persisted Isolation Forest capabilities. It is agentic orchestration: each specialized node owns a distinct tool boundary, returns evidence into typed shared state, and connects through explicit graph edges to verification and response nodes.

The router uses a small deterministic keyword classifier when no provider key is available. The shared configured Gemini or OpenAI JSON classifier is used when selected and configured; malformed output or provider errors fall back to deterministic routing. Agent selection is restricted to `document`, `sql`, and `anomaly`. Independently selected agents fan out through LangGraph conditional edges and join at verification.

All LLM-backed components use shared secret-safe settings in `src/llm/`. Gemini is the default; configure `FINSIGHT_LLM_PROVIDER=gemini` and `GEMINI_API_KEY`, or choose OpenAI and set `OPENAI_API_KEY`. Keys can come from environment, Streamlit secrets, or ignored local `.env`. Missing credentials preserve deterministic routing and local tools. Execution traces record routing mode, sanitized warnings, latency, and available token usage, never credentials.

## Agents

- **Document research** calls the existing `RAGPipeline` and preserves retrieved chunks and page citations. If generation is unavailable, it returns the retrieved passages as evidence and abstains from producing an answer.
- **SQL analysis** delegates exclusively to `TextToSQLPipeline.ask`, which performs schema-aware generation, validation and read-only execution. The graph does not execute SQL itself.
- **Anomaly investigation** calls `run_anomaly_pipeline(train=False)` with the saved model, so questions do not retrain it. Findings are labeled potential anomalies, not confirmed fraud.
- **Verification** checks citation references against retrieved chunks, SQL execution and row-count consistency, agent failures, and the anomaly caveat. It reports issues without rewriting numerical evidence.
- **Response** deterministically formats the evidence by default. It does not synthesize new numerical claims. The component results remain available as structured fields in the graph output.

## Shared state and observability

`FinancialState` in `state.py` records the question, class, selected agents, per-component results, evidence, verification findings, final answer, status, errors and warnings. Additive reducers collect evidence and errors from parallel agent nodes; dict reducers merge per-agent status and timing. API keys never enter graph state. The run result contains an execution trace with ID, question, selected agents, statuses, durations and errors. Structured logging omits the question and financial payloads.

## Run the graph

From the project root with the existing virtual environment active:

```powershell
python -c "from src.agents.financial_graph import run_financial_question; print(run_financial_question('Show the top 5 vendors by payment amount.')['final_answer'])"
```

Example routing:

- “What does the RBI annual report say about expenditure?” → document.
- “Show the top 5 vendors by payment amount.” → SQL.
- “Find unusual transactions.” → anomaly.
- “Explain the cash decrease using financial reports and transaction data.” → document + SQL, concurrently.

Configure `GEMINI_API_KEY` (default provider) or select OpenAI with `FINSIGHT_LLM_PROVIDER=openai` and `OPENAI_API_KEY` in a local `.env` for model-based routing/RAG/SQL. No credentials are committed or required for deterministic graph tests. Without provider configuration, SQL reports that generation is unavailable; document retrieval still works and may return passages or its insufficiency response.

## Validation and tests

Run the agent tests:

```powershell
python -m pytest tests/test_agents.py -q
```

Run the full project suite:

```powershell
python -m pytest -q
```

Tests inject deterministic component adapters and exercise actual compiled LangGraph routing, parallel collection, failure handling, evidence verification, response formatting, and no-retraining behavior. Live model calls are not needed.

## Limitations

Routing uses broad deterministic keyword signals unless an API key is configured. The deterministic response is evidence-oriented and does not provide model-written synthesis. The Isolation Forest's flags are screening signals; model quality and precision are bounded by its existing training and evaluation results. Cross-currency totals should not be combined unless a query explicitly handles currency conversion.
