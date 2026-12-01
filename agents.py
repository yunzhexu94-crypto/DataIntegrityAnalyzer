# Course: SWE 270P - Engineering AI Software Systems
# Assignment: Final Project - AI Coder (Multi-Agent System with MCP)
# Group 9 Members & Student IDs:
#   - Yunzhe Xu (22843688)
#   - Bo Huang (96107407)
#   - Zili Feng (72651233)
#   - Shuai Fan (75816524)

"""
agents.py
Multi-Agent System with Model Context Protocol (MCP) Client Integration.
Defines four specialized agents (ArchitectAgent, CoderAgent, TesterAgent, ReviewerAgent)
and the MultiAgentOrchestrator that coordinates their collaboration strictly via MCP tool calls.
"""

import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from usage_tracker import AgentUsageTracker


def clean_code_output(raw_text: str) -> str:
    """
    Strips markdown code fences (e.g., ```python ... ```) from LLM output
    so the resulting code can be parsed by AST and executed directly.

    Parameters:
        raw_text (str): Raw text returned by the LLM.

    Returns:
        str: Clean Python source code.
    """
    if not raw_text:
        return ""
    text = raw_text.strip()
    match = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def call_gemini_resilient(
    client: genai.Client,
    model_id: str,
    prompt: str,
    agent_name: str,
    purpose: str,
    tracker: AgentUsageTracker,
    max_retries: int = 3,
    initial_delay: float = 2.0,
) -> str:
    """
    Calls the Gemini API with exponential backoff for 429 rate-limit errors
    and records token usage per agent in the centralized AgentUsageTracker.

    Parameters:
        client (genai.Client): Initialized Google GenAI client.
        model_id (str): Gemini model ID (e.g., 'gemini-2.5-flash-lite').
        prompt (str): Input prompt string.
        agent_name (str): Name of the calling agent for usage attribution.
        purpose (str): Description of the LLM step.
        tracker (AgentUsageTracker): Tracker instance recording API calls and tokens.
        max_retries (int): Maximum retry attempts on 429 errors.
        initial_delay (float): Initial backoff delay in seconds.

    Returns:
        str: Generated text response from Gemini.
    """
    fallback_model = "gemini-2.5-flash" if model_id != "gemini-2.5-flash" else "gemini-3.5-flash-lite"
    models_to_try = [model_id, fallback_model]
    last_exc = None

    for active_model in models_to_try:
        delay = initial_delay
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(model=active_model, contents=prompt)
                tracker.record_llm_call(
                    agent_name=agent_name,
                    model_id=active_model,
                    purpose=purpose,
                    response=response,
                )
                return response.text if hasattr(response, "text") and response.text else ""
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                is_transient = any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
                is_not_found = "404" in err_str or "NOT_FOUND" in err_str
                if is_not_found:
                    break
                if is_transient and attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    break
    raise RuntimeError(f"{agent_name} Gemini API call failed: {last_exc}")


@dataclass
class PipelineResult:
    """
    Holds all outputs produced by the Multi-Agent MCP pipeline for UI display.
    """
    architecture_spec: str = ""
    app_filename: str = "data_integrity_analyzer.py"
    app_code: str = ""
    test_filename: str = "test_data_integrity_analyzer.py"
    test_code: str = ""
    test_passed: bool = False
    test_output: str = ""
    mcp_trace: List[str] = field(default_factory=list)
    usage_markdown: str = ""


class BaseMCPAgent:
    """
    Base class for all specialized agents. Provides shared helpers to call
    Gemini and invoke MCP tools over an active MCP ClientSession.
    """

    def __init__(
        self,
        name: str,
        role: str,
        client: genai.Client,
        model_id: str,
        tracker: AgentUsageTracker,
        trace_log: List[str],
    ):
        """
        Initializes an agent with its identity, LLM client, tracker, and shared trace log.
        """
        self.name = name
        self.role = role
        self.client = client
        self.model_id = model_id
        self.tracker = tracker
        self.trace_log = trace_log

    def ask_llm(self, prompt: str, purpose: str) -> str:
        """
        Sends a prompt to Gemini attributed to this specific agent.
        """
        self.trace_log.append(f"[{self.name}] LLM Call -> {purpose}")
        return call_gemini_resilient(
            client=self.client,
            model_id=self.model_id,
            prompt=prompt,
            agent_name=self.name,
            purpose=purpose,
            tracker=self.tracker,
        )

    async def call_mcp(self, session: ClientSession, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Invokes a tool on the MCP server and logs the protocol interaction.

        Parameters:
            session (ClientSession): Active MCP client session connected to `mcp_server.py`.
            tool_name (str): Registered MCP tool name.
            arguments (Dict[str, Any]): JSON-serializable arguments for the tool.

        Returns:
            str: Text payload returned by the MCP tool.
        """
        arg_preview = {k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in arguments.items()}
        self.trace_log.append(f"[{self.name}] MCP call_tool('{tool_name}', {arg_preview})")
        result = await session.call_tool(tool_name, arguments=arguments)
        text_parts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(text_parts)


class ArchitectAgent(BaseMCPAgent):
    """
    Agent 1: Translates the software description and functional requirements into a
    structured Python module architecture and saves it via MCP.
    """

    async def run(self, session: ClientSession, description: str, requirements: str, app_filename: str) -> str:
        """
        Generates an architecture specification and persists `architecture_spec.md` via MCP.
        """
        prompt = f"""You are the Lead Software Architect.
Design a clean, modular, single-file Python implementation (`{app_filename}`) for the following software application.

Software Description:
{description}

Functional Requirements:
{requirements}

Output a concise Markdown architecture specification covering:
1. Core classes and functions with exact names, parameters, and return types.
2. Data structures and validation rules (e.g., consistency, accuracy, completeness, validity checks).
3. Edge cases and error handling behavior (e.g., empty datasets, missing values, invalid types).
Keep it practical and directly implementable in pure Python (standard library + pandas if helpful, no external paid APIs).
"""
        spec = self.ask_llm(prompt, purpose="Design Architecture Specification")
        await self.call_mcp(session, "save_project_artifact", {
            "filename": "architecture_spec.md",
            "content": spec,
        })
        return spec


class CoderAgent(BaseMCPAgent):
    """
    Agent 2: Reads the architecture specification via MCP, generates complete executable
    Python code, validates syntax via MCP, and saves the module.
    """

    async def run(self, session: ClientSession, description: str, requirements: str, app_filename: str) -> str:
        """
        Reads `architecture_spec.md` through MCP, writes executable Python code,
        validates syntax with `validate_python_syntax`, and saves the code via MCP.
        """
        spec = await self.call_mcp(session, "read_project_artifact", {"filename": "architecture_spec.md"})
        prompt = f"""You are a Senior Python Developer.
Implement the complete, executable Python module `{app_filename}` based strictly on the specification below.

Software Description:
{description}

Requirements:
{requirements}

Architecture Specification:
{spec}

Rules:
- Include top-level file comments with Group 9 member names and IDs: Yunzhe Xu (22843688), Bo Huang (96107407), Zili Feng (72651233), Shuai Fan (75816524).
- Write clear docstrings and comments explaining every class, function, and method.
- Use only Python standard library modules (csv, json, re, statistics, collections, typing, dataclasses, etc.) so it runs reliably anywhere without missing dependencies.
- Return ONLY raw Python code (no markdown fences).
"""
        code = clean_code_output(self.ask_llm(prompt, purpose="Generate Application Code"))

        # Validate syntax via MCP tool; if invalid, ask LLM once to fix syntax
        val_raw = await self.call_mcp(session, "validate_python_syntax", {"code": code})
        val = json.loads(val_raw)
        if not val.get("valid", False):
            fix_prompt = f"Fix the Python syntax error ({val.get('message')} at line {val.get('line')}) in this code. Return ONLY raw Python code:\n\n{code}"
            code = clean_code_output(self.ask_llm(fix_prompt, purpose="Fix Syntax Error"))

        await self.call_mcp(session, "save_project_artifact", {
            "filename": app_filename,
            "content": code,
        })
        return code


class TesterAgent(BaseMCPAgent):
    """
    Agent 3: Reads the architecture spec and application code via MCP, writes a
    comprehensive pytest suite, validates syntax, saves it, and runs pytest via MCP.
    """

    async def run(self, session: ClientSession, app_filename: str, test_filename: str) -> Tuple[str, bool, str]:
        """
        Generates pytest unit tests for `app_filename` and executes them via MCP `execute_pytest_suite`.
        """
        spec = await self.call_mcp(session, "read_project_artifact", {"filename": "architecture_spec.md"})
        app_code = await self.call_mcp(session, "read_project_artifact", {"filename": app_filename})
        module_name = Path(app_filename).stem

        prompt = f"""You are a QA & Test Automation Engineer.
Write a comprehensive `pytest` test file `{test_filename}` that thoroughly tests `{module_name}` (imported via `import {module_name}` or `from {module_name} import ...`).

Architecture Specification:
{spec}

Application Code (`{app_filename}`):
{app_code}

Rules:
- Import directly from `{module_name}` using exact class/function names present in the Application Code.
- Include unit tests for normal cases, edge cases (empty data, nulls, duplicates, out-of-range values), and error handling.
- Include docstrings explaining each test function.
- Return ONLY raw Python pytest code (no markdown fences).
"""
        test_code = clean_code_output(self.ask_llm(prompt, purpose="Generate Pytest Suite"))

        # Validate test syntax via MCP
        val_raw = await self.call_mcp(session, "validate_python_syntax", {"code": test_code})
        val = json.loads(val_raw)
        if not val.get("valid", False):
            fix_prompt = f"Fix the Python syntax error ({val.get('message')} at line {val.get('line')}) in this pytest file. Return ONLY raw Python code:\n\n{test_code}"
            test_code = clean_code_output(self.ask_llm(fix_prompt, purpose="Fix Test Syntax Error"))

        await self.call_mcp(session, "save_project_artifact", {
            "filename": test_filename,
            "content": test_code,
        })

        exec_raw = await self.call_mcp(session, "execute_pytest_suite", {
            "app_filename": app_filename,
            "test_filename": test_filename,
        })
        exec_res = json.loads(exec_raw)
        return test_code, bool(exec_res.get("passed", False)), exec_res.get("output", "")


class ReviewerAgent(BaseMCPAgent):
    """
    Agent 4: Inspects pytest failure logs and source files via MCP, repairs bugs in the
    application or test code, saves the fix, and re-runs pytest via MCP.
    """

    async def run(
        self,
        session: ClientSession,
        app_filename: str,
        test_filename: str,
        failure_output: str,
    ) -> Tuple[str, str, bool, str]:
        """
        Repairs failing code or test mismatches using MCP tools and verifies with `execute_pytest_suite`.
        """
        app_code = await self.call_mcp(session, "read_project_artifact", {"filename": app_filename})
        test_code = await self.call_mcp(session, "read_project_artifact", {"filename": test_filename})

        prompt = f"""You are a Senior Debugging & Code Review Engineer.
The pytest suite failed. Analyze the failure output and fix the bug in EITHER `{app_filename}` or `{test_filename}` (or both if needed).

Application Code (`{app_filename}`):
{app_code}

Test Code (`{test_filename}`):
{test_code}

Pytest Failure Output:
{failure_output}

Return your response in EXACTLY two sections using these markers:
=== APP_CODE ===
<complete updated {app_filename} raw Python code>
=== TEST_CODE ===
<complete updated {test_filename} raw Python code>
"""
        reply = self.ask_llm(prompt, purpose="Debug & Repair Failing Tests")
        if "=== APP_CODE ===" in reply and "=== TEST_CODE ===" in reply:
            parts = reply.split("=== TEST_CODE ===")
            new_app = clean_code_output(parts[0].replace("=== APP_CODE ===", ""))
            new_test = clean_code_output(parts[1])
        else:
            new_app, new_test = app_code, test_code

        await self.call_mcp(session, "save_project_artifact", {"filename": app_filename, "content": new_app})
        await self.call_mcp(session, "save_project_artifact", {"filename": test_filename, "content": new_test})

        exec_raw = await self.call_mcp(session, "execute_pytest_suite", {
            "app_filename": app_filename,
            "test_filename": test_filename,
        })
        exec_res = json.loads(exec_raw)
        return new_app, new_test, bool(exec_res.get("passed", False)), exec_res.get("output", "")


class MultiAgentOrchestrator:
    """
    Coordinates ArchitectAgent -> CoderAgent -> TesterAgent -> ReviewerAgent
    over a live MCP stdio connection to `mcp_server.py`.
    """

    def __init__(self, api_key: str, model_id: str = "gemini-3.5-flash-lite", workspace_dir: str = "generated_output"):
        """
        Initializes the Gemini client, usage tracker, and workspace directory.
        """
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.workspace_dir = str(Path(workspace_dir).resolve())
        os.makedirs(self.workspace_dir, exist_ok=True)
        self.tracker = AgentUsageTracker(log_file_path=os.path.join(self.workspace_dir, "usage_log.json"))

    async def run_pipeline_async(
        self,
        description: str,
        requirements: str,
        app_filename: str = "data_integrity_analyzer.py",
        max_repair_rounds: int = 2,
    ) -> PipelineResult:
        """
        Spawns the MCP server subprocess, establishes an MCP ClientSession, lists available
        MCP tools, and runs all 4 agents sequentially with an automated test-repair loop.

        Parameters:
            description (str): Software description from the UI.
            requirements (str): Functional requirements list from the UI.
            app_filename (str): Target filename for the generated Python application.
            max_repair_rounds (int): Maximum ReviewerAgent repair attempts if pytest fails.

        Returns:
            PipelineResult: Complete artifacts, test results, MCP trace, and token usage report.
        """
        self.tracker.reset()
        result = PipelineResult(
            app_filename=app_filename,
            test_filename=f"test_{Path(app_filename).stem}.py",
        )

        server_script = str(Path(__file__).parent / "mcp_server.py")
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[server_script],
            env={**os.environ, "MCP_WORKSPACE_DIR": self.workspace_dir},
        )

        # In Google Colab / Jupyter, sys.stderr is an ipykernel OutStream without .fileno(),
        # which causes uvloop subprocess_exec to raise io.UnsupportedOperation("fileno").
        # Temporarily restoring sys.__stderr__ (real OS fd 2) makes stdio_client work cleanly.
        orig_stderr = sys.stderr
        real_stderr = sys.__stderr__ if getattr(sys.__stderr__, "fileno", None) else open(os.devnull, "w")
        sys.stderr = real_stderr
        try:
            async with stdio_client(server_params, errlog=real_stderr) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    tool_names = [t.name for t in tools_resp.tools]
                    result.mcp_trace.append(f"[MCP Client] Connected to mcp_server.py | Available tools: {tool_names}")

                    architect = ArchitectAgent("ArchitectAgent", "System Designer", self.client, self.model_id, self.tracker, result.mcp_trace)
                    coder = CoderAgent("CoderAgent", "Implementation Engineer", self.client, self.model_id, self.tracker, result.mcp_trace)
                    tester = TesterAgent("TesterAgent", "QA Engineer", self.client, self.model_id, self.tracker, result.mcp_trace)
                    reviewer = ReviewerAgent("ReviewerAgent", "Debugging Engineer", self.client, self.model_id, self.tracker, result.mcp_trace)

                    # Step 1: Architect designs specification
                    result.architecture_spec = await architect.run(session, description, requirements, result.app_filename)

                    # Step 2: Coder implements application
                    result.app_code = await coder.run(session, description, requirements, result.app_filename)

                    # Step 3: Tester writes & executes pytest suite
                    result.test_code, result.test_passed, result.test_output = await tester.run(
                        session, result.app_filename, result.test_filename
                    )

                    # Step 4: Reviewer repairs if any test fails
                    round_idx = 0
                    while not result.test_passed and round_idx < max_repair_rounds:
                        round_idx += 1
                        result.mcp_trace.append(f"[Orchestrator] Tests failed; invoking ReviewerAgent (round {round_idx})")
                        result.app_code, result.test_code, result.test_passed, result.test_output = await reviewer.run(
                            session, result.app_filename, result.test_filename, result.test_output
                        )

                    # Step 5: Query usage report via MCP tool
                    await coder.call_mcp(session, "get_usage_report", {})
                    result.usage_markdown = self.tracker.format_markdown_report()
        finally:
            sys.stderr = orig_stderr

        return result

    def run_pipeline(
        self,
        description: str,
        requirements: str,
        app_filename: str = "data_integrity_analyzer.py",
        max_repair_rounds: int = 2,
    ) -> PipelineResult:
        """
        Synchronous wrapper around `run_pipeline_async` for Gradio callbacks.
        """
        return asyncio.run(
            self.run_pipeline_async(
                description=description,
                requirements=requirements,
                app_filename=app_filename,
                max_repair_rounds=max_repair_rounds,
            )
        )
