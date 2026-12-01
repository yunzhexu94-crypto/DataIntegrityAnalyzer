[README.md](https://github.com/user-attachments/files/35585498/README.md)
# SWE 270P Final Project: AI Coder (Multi-Agent System with MCP)

**Group 9 — Assigned Software Description:** *Data Integrity Analyzer*  
**Members:**
- Yunzhe Xu (`22843688`)
- Bo Huang (`96107407`)
- Zili Feng (`72651233`)
- Shuai Fan (`75816524`)

---

## 1. System Architecture & MCP Integration

This project implements a multi-agent **AI Coder** system that accepts a software description and functional requirements via a Gradio UI and generates **executable Python code** and **executable pytest test cases**, with full **Model Context Protocol (MCP)** integration and **per-agent LLM usage tracking**.

### Multi-Agent Roles & Collaboration Pattern
1. **ArchitectAgent (`agents.py`)**: Translates the software description and requirements into a modular design (`architecture_spec.md`) and persists it via MCP `save_project_artifact`.
2. **CoderAgent (`agents.py`)**: Reads `architecture_spec.md` via MCP `read_project_artifact`, generates executable Python code (`data_integrity_analyzer.py`), validates AST syntax via MCP `validate_python_syntax`, and saves it.
3. **TesterAgent (`agents.py`)**: Reads both the spec and generated code via MCP, writes a `pytest` suite (`test_data_integrity_analyzer.py`), validates syntax, saves it, and runs `execute_pytest_suite` via MCP.
4. **ReviewerAgent (`agents.py`)**: If any tests fail, inspects the failure traceback and artifacts via MCP, repairs the code/tests, and re-runs `execute_pytest_suite` (feedback loop).

### MCP Server (`mcp_server.py`)
Implemented with `FastMCP` over `stdio` transport (`StdioServerParameters` + `ClientSession`), exposing 5 tools:
- `save_project_artifact(filename, content)`
- `read_project_artifact(filename)`
- `validate_python_syntax(code)`
- `execute_pytest_suite(app_filename, test_filename)`
- `get_usage_report()`

### Per-Agent LLM Usage Tracking (`usage_tracker.py`)
`AgentUsageTracker` extracts `prompt_token_count`, `candidates_token_count`, `thoughts_token_count`, and `total_token_count` from every Gemini response's `usage_metadata`, attributing API calls and tokens to each individual agent.

---

## 2. Inspiration & Attribution

Our architectural design was inspired by **[OpenHands](https://github.com/OpenHands/OpenHands)**, specifically:
- Separating the **Agent Orchestrator** from the **Tool Execution Runtime** using standardized **MCP (`stdio`)** tool discovery and invocation (`list_tools` / `call_tool`), avoiding tight coupling to a single runtime.
- Adopting an **Action–Observation feedback loop** (inspired by OpenHands' `CodeActAgent` / `AgentController`), where `TesterAgent` executes `pytest` and feeds failure observations back to `ReviewerAgent` for iterative repair.
- Maintaining an explicit **Trace / Event Log** (`mcp_trace`) of every agent action and MCP tool call.

All code in this repository (`mcp_server.py`, `agents.py`, `usage_tracker.py`, `app.py`) was written from scratch as a lightweight, self-contained implementation tailored for Google Colab and local Python without requiring Docker.

---

## 3. Quick Start (Local or Google Colab)

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
python app.py
```

Or open `SWE270P_Final_Project.ipynb` in Google Colab, add `GEMINI_API_KEY` to Colab Secrets, and run all cells to launch the public Gradio link.


## 4. Functional Requirements (*Data Integrity Analyzer*)

- **Multi-Source Data Ingestion**: Load tabular data from UTF-8 CSV files, lists of dictionaries, and `pandas.DataFrame` objects, with input and DataFrame validation.
- **Completeness Analysis**: Evaluate missing/null values, `NaN`, empty strings, and whitespace-only cells per column and across the dataset, reporting missing counts, completeness percentages, and overall completeness score.
- **Consistency Analysis**: Detect duplicate rows and mixed Python data types within columns, reporting type conflicts and consistency score.
- **Accuracy Analysis**: Detect numeric outliers (via IQR or Z-score) and check user-defined numeric boundary constraints.
- **Validity & Schema Checking**: Validate values against user-defined schema rules (expected types, regex patterns, allowed enum values without `bool`/`int` coercion issues, and date formats).
