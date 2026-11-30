# Course: SWE 270P - Engineering AI Software Systems
# Assignment: Final Project - AI Coder (Multi-Agent System with MCP)
# Group 9 Members & Student IDs:
#   - Yunzhe Xu (22843688)
#   - Bo Huang (96107407)
#   - Zili Feng (72651233)
#   - Shuai Fan (75816524)

"""
mcp_server.py
Model Context Protocol (MCP) Server implemented with MCPServer (mcp 2.x) / FastMCP (mcp 1.x).
Provides standardized tools over stdio transport so that multiple agents
(Architect, Coder, Tester, Reviewer) can share artifacts, validate syntax,
execute pytest suites, and query LLM usage metrics through MCP.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

# Initialize the MCP server instance
mcp = MCPServer("ai-coder-mcp-server")

# Workspace directory where generated specs, code, tests, and usage logs are stored
WORKSPACE_DIR = Path(os.environ.get("MCP_WORKSPACE_DIR", "generated_output")).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_path(filename: str) -> Path:
    """
    Resolves a filename safely inside WORKSPACE_DIR to prevent path traversal.

    Parameters:
        filename (str): Relative filename (e.g., 'data_integrity_analyzer.py').

    Returns:
        Path: Sanitized absolute path inside WORKSPACE_DIR.
    """
    clean_name = Path(filename).name
    return WORKSPACE_DIR / clean_name


@mcp.tool()
def save_project_artifact(filename: str, content: str) -> str:
    """
    Saves a generated project artifact (architecture spec, Python module, or test suite)
    into the shared MCP workspace so downstream agents can access it.

    Parameters:
        filename (str): Target filename (e.g., 'architecture_spec.md', 'app_code.py').
        content (str): Text content to write to the file.

    Returns:
        str: Confirmation message with the saved file path and byte count.
    """
    target = _safe_path(filename)
    target.write_text(content, encoding="utf-8")
    return json.dumps({
        "status": "saved",
        "filename": target.name,
        "path": str(target),
        "bytes": len(content.encode("utf-8")),
    })


@mcp.tool()
def read_project_artifact(filename: str) -> str:
    """
    Reads an existing artifact from the shared MCP workspace.
    Used by CoderAgent, TesterAgent, and ReviewerAgent to inspect upstream outputs.

    Parameters:
        filename (str): Name of the file in the MCP workspace.

    Returns:
        str: File contents or an error JSON string if the file does not exist.
    """
    target = _safe_path(filename)
    if not target.exists():
        return json.dumps({"status": "error", "message": f"File '{target.name}' not found."})
    return target.read_text(encoding="utf-8")


@mcp.tool()
def validate_python_syntax(code: str) -> str:
    """
    Performs static AST syntax validation on generated Python code before saving or testing.

    Parameters:
        code (str): Python source code string to parse.

    Returns:
        str: JSON string indicating `valid: true` or `valid: false` with syntax error details.
    """
    try:
        ast.parse(code)
        return json.dumps({"valid": True, "message": "Python syntax is valid."})
    except SyntaxError as e:
        return json.dumps({
            "valid": False,
            "line": e.lineno,
            "offset": e.offset,
            "message": f"SyntaxError: {e.msg}",
        })


@mcp.tool()
def execute_pytest_suite(app_filename: str, test_filename: str) -> str:
    """
    Executes pytest in a clean subprocess against the generated application module
    and its corresponding test file inside the MCP workspace.

    Parameters:
        app_filename (str): Filename of the generated application code.
        test_filename (str): Filename of the generated pytest test suite.

    Returns:
        str: JSON summary containing `passed` (bool), `returncode`, and `output` logs.
    """
    app_path = _safe_path(app_filename)
    test_path = _safe_path(test_filename)

    if not app_path.exists():
        return json.dumps({"passed": False, "returncode": -1, "output": f"Missing app file: {app_filename}"})
    if not test_path.exists():
        return json.dumps({"passed": False, "returncode": -1, "output": f"Missing test file: {test_filename}"})

    env = {**os.environ, "PYTHONPATH": str(WORKSPACE_DIR)}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", str(test_path)],
        cwd=str(WORKSPACE_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    combined_output = (proc.stdout + "\n" + proc.stderr).strip()
    return json.dumps({
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": combined_output[-4000:],
    })


@mcp.tool()
def get_usage_report() -> str:
    """
    Reads the centralized LLM usage log from the MCP workspace and returns
    per-agent API call counts and token usage statistics.

    Returns:
        str: JSON string with totals and per-agent breakdown.
    """
    usage_path = _safe_path("usage_log.json")
    if not usage_path.exists():
        return json.dumps({"totals": {"api_calls": 0, "total_tokens": 0}, "by_agent": {}})
    return usage_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    # Run the MCP server over standard input/output (stdio) transport
    mcp.run(transport="stdio")
