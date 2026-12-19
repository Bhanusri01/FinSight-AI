# FinSight Text-to-SQL

Text-to-SQL translates a natural-language financial question into a read-only query over the existing SQLite database. It does not alter `data/finsight.db` or its schema.

Provider configuration is shared with RAG and LangGraph through `src/llm/config.py`: environment, Streamlit secrets, then local `.env`. See `.env.example` for model and bounded timeout/retry settings. Errors are sanitized, and successful responses include model/latency/token metrics when supplied. The existing validator remains the required gate before execution.

## Architecture

1. `schema_inspector.py` opens the configured existing database read-only and discovers tables, columns, declared SQLite types, primary keys, and foreign keys. It adds short table descriptions for prompt context.
2. `sql_generator.py` gives the discovered schema and question to a modular provider. Gemini is used by default with `GEMINI_API_KEY` and `GEMINI_MODEL`; set `FINSIGHT_LLM_PROVIDER=openai` to use OpenAI. The provider requests SQLite SELECT SQL plus named bind parameters as JSON and is reminded to use the correct transaction/payment tables, keep different currencies separate, and use half-open date ranges. SQLGlot validation and read-only execution are mandatory for either model.
3. `sql_validator.py` parses with SQLGlot's SQLite dialect. It accepts one SELECT, checks live tables and columns, rejects ambiguous references, CTEs/subqueries/set operations, comments, constant-comparison injection patterns, unsafe functions, internal tables, and mismatched bind parameters. It enforces a parameterized positive LIMIT when present.
4. `sql_executor.py` validates again, opens the database with SQLite `mode=ro`, enables `query_only`, installs a SQLite authorizer, enforces a progress-handler timeout, and caps output rows. SQL values are passed separately using named parameters.
5. `result_formatter.py` returns a concise row-count explanation and a structured table. `text_to_sql_pipeline.py` connects the stages and returns generation, validation, execution, result, truncation, and error fields consistently.

The query ceiling defaults to 500 returned rows and the execution timeout to 5 seconds. Both can be configured on `SQLValidator`, `SQLExecutor`, or `TextToSQLPipeline`. `data/finsight.db` is the default target; constructors accept another path for isolated tests.

## Configure Gemini or OpenAI

Install dependencies in the project environment, copy `.env.example` to `.env`, and set your API key:

```powershell
Copy-Item .env.example .env
# Edit .env and replace the placeholder value locally.
```

`.env` is ignored by Git. Never put a real key in source code, tests, or `.env.example`. Gemini is the default and uses `GEMINI_API_KEY`; select OpenAI with `FINSIGHT_LLM_PROVIDER=openai` and set `OPENAI_API_KEY`. If credentials are absent, generation returns a configuration message and does not claim SQL was generated. Tests use deterministic mocks and do not contact either provider.

## Example use

```python
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

response = TextToSQLPipeline().ask("Show me the top 5 vendors by total payment amount.")
print(response["generated_sql"])
print(response["table"])  # response fields also expose columns/result_rows
print(response["explanation"])
```

Responses have `original_question`, `generated_sql`, `validation_status`, `execution_status`, `columns`, `result_rows`, `result_count`, `explanation`, `error_message`, and `truncated`. A top-N query returns the requested count subject to the global row ceiling. Empty matches return an empty `result_rows` list and an explicit explanation.

Example questions covered by the deterministic evaluation include total transaction/payment counts, top vendors by payment amount, monthly cash flows, a January 2025 balance, overdue payments, anomaly rows, filtered aggregation, a vendors/transactions join, and a nonexistent vendor lookup. Expected values are read from the current SQLite database, not fabricated.

## Run tests

From the project root:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

`src/evaluation/test_text_to_sql.py` provides ten financial question scenarios with mocked SQL generation. `tests/test_text_to_sql.py` covers destructive SQL rejection, injection, unknown schema objects, unsafe functions, read-only execution, row caps, timeout behavior, missing-key handling, and source/database integrity. Existing database and RAG tests run in the same suite.
