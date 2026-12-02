# Course: SWE 270P - Engineering AI Software Systems
# Assignment: Final Project - AI Coder (Multi-Agent System with MCP)
# Group 9 Members & Student IDs:
#   - Yunzhe Xu (22843688)
#   - Bo Huang (96107407)
#   - Zili Feng (72651233)
#   - Shuai Fan (75816524)

"""
app.py
Gradio User Interface for SWE 270P Final Project: AI Coder (Data Integrity Analyzer).
Receives a software description and functional requirements, orchestrates the 4-agent
MCP pipeline, and displays executable application code, executable pytest test cases,
live test execution output, MCP communication trace, and per-agent LLM usage metrics.
"""

import os
from pathlib import Path
import gradio as gr

from agents import MultiAgentOrchestrator

# Default software description assigned to Group 9
DEFAULT_DESCRIPTION = (
    "The Data Integrity Analyzer is a software application that analyzes and evaluates "
    "the integrity of data sets, helping users identify and address data quality issues. "
    "It performs checks on data consistency, accuracy, completeness, and validity, "
    "providing users with a comprehensive assessment of the overall data integrity."
)

# Group 9 defined functional requirements for Data Integrity Analyzer
DEFAULT_REQUIREMENTS = """1. Dataset Ingestion: Load tabular datasets from CSV files or in-memory lists of dictionaries, handling empty datasets gracefully.
2. Completeness Check: Detect missing/null/empty values per column and compute completeness percentage.
3. Consistency Check: Detect duplicate records and conflicting data types within the same column.
4. Accuracy Check: Identify statistical outliers (e.g., IQR or Z-score) and out-of-range numeric values against user-defined bounds.
5. Validity Check: Validate field formats against expected schemas (data types, regex patterns such as email/date, and allowed enum values).
6. Comprehensive Integrity Report: Aggregate all four dimensions into an overall integrity score (0-100) and structured summary report."""

SUPPORTED_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


def get_initial_api_key() -> str:
    """
    Attempts to load GEMINI_API_KEY from Colab Secrets or environment variables.

    Returns:
        str: API key string if found, otherwise empty string.
    """
    try:
        from google.colab import userdata  # type: ignore
        key = userdata.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


async def run_ai_coder_pipeline(
    description: str,
    requirements: str,
    app_filename: str,
    model_id: str,
    user_api_key: str,
):
    """
    Async Gradio button callback that runs the 4-agent MCP pipeline and returns
    all generated artifacts, test results, MCP trace, and per-agent usage stats.
    Using `async def` avoids event-loop conflicts inside Google Colab / Jupyter.
    """
    if not description.strip() or not requirements.strip():
        raise gr.Error("Please provide both a software description and functional requirements.")

    effective_key = user_api_key.strip() if user_api_key and user_api_key.strip() else get_initial_api_key()
    if not effective_key:
        raise gr.Error("GEMINI_API_KEY is required. Enter it in Settings or Colab Secrets.")

    clean_filename = app_filename.strip() or "data_integrity_analyzer.py"
    if not clean_filename.endswith(".py"):
        clean_filename += ".py"

    workspace_dir = str(Path("generated_output").resolve())
    orchestrator = MultiAgentOrchestrator(
        api_key=effective_key,
        model_id=model_id,
        workspace_dir=workspace_dir,
    )

    try:
        res = await orchestrator.run_pipeline_async(
            description=description.strip(),
            requirements=requirements.strip(),
            app_filename=clean_filename,
        )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise gr.Error(f"Pipeline failed: {type(exc).__name__}: {exc}")

    status_banner = (
        f"### ✅ All Generated Pytest Cases Passed! (`{res.test_filename}`)"
        if res.test_passed
        else f"### ⚠️ Some Tests Failed (`{res.test_filename}`)"
    )
    trace_md = "\n".join(f"- `{line}`" for line in res.mcp_trace)
    app_path = os.path.join(workspace_dir, res.app_filename)
    test_path = os.path.join(workspace_dir, res.test_filename)

    return (
        res.app_code,
        res.test_code,
        f"{status_banner}\n\n```text\n{res.test_output}\n```",
        trace_md,
        res.usage_markdown,
        res.architecture_spec,
        app_path if os.path.exists(app_path) else None,
        test_path if os.path.exists(test_path) else None,
    )


def build_ui() -> gr.Blocks:
    """
    Constructs and returns the Gradio Blocks web application.

    Returns:
        gr.Blocks: Configured Gradio interface.
    """
    initial_key = get_initial_api_key()

    with gr.Blocks(title="AI Coder (MCP Multi-Agent) | SWE 270P Group 9", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
# 🤖 AI Coder — Multi-Agent System with MCP
**UCI SWE 270P Final Project (Group 9: Data Integrity Analyzer)**  
*Members: Yunzhe Xu (22843688), Bo Huang (96107407), Zili Feng (72651233), Shuai Fan (75816524)*
"""
        )

        with gr.Row():
            with gr.Column(scale=4):
                desc_input = gr.Textbox(
                    label="Software Description",
                    value=DEFAULT_DESCRIPTION,
                    lines=4,
                )
                req_input = gr.Textbox(
                    label="Functional Requirements",
                    value=DEFAULT_REQUIREMENTS,
                    lines=8,
                )
                with gr.Accordion("⚙️ MCP & LLM Settings", open=False):
                    filename_input = gr.Textbox(
                        label="Target Output Filename",
                        value="data_integrity_analyzer.py",
                    )
                    model_dropdown = gr.Dropdown(
                        choices=SUPPORTED_MODELS,
                        value="gemini-3.5-flash-lite",
                        label="Gemini Model",
                    )
                    api_key_box = gr.Textbox(
                        label="GEMINI_API_KEY (Optional if set in Colab Secrets / env)",
                        value=initial_key,
                        type="password",
                        placeholder="AIzaSy...",
                    )
                run_btn = gr.Button("🚀 Generate Application & Tests via MCP", variant="primary")

                with gr.Row():
                    app_download = gr.File(label="Download Generated Code")
                    test_download = gr.File(label="Download Pytest Suite")

            with gr.Column(scale=6):
                with gr.Tabs():
                    with gr.TabItem("📄 Executable Code"):
                        app_code_out = gr.Code(label="Generated Application Code", language="python", lines=18)
                    with gr.TabItem("🧪 Executable Tests & Results"):
                        test_code_out = gr.Code(label="Generated Pytest Suite", language="python", lines=14)
                        test_result_out = gr.Markdown(value="*Test execution results will appear here.*")
                    with gr.TabItem("🔗 MCP Agent Trace"):
                        mcp_trace_out = gr.Markdown(value="*MCP server/client tool calls will appear here.*")
                    with gr.TabItem("📊 LLM Usage Tracking"):
                        usage_out = gr.Markdown(value="*Per-agent API calls and token usage will appear here.*")
                    with gr.TabItem("📐 Architecture Spec"):
                        spec_out = gr.Markdown(value="*ArchitectAgent specification will appear here.*")

        run_btn.click(
            fn=run_ai_coder_pipeline,
            inputs=[desc_input, req_input, filename_input, model_dropdown, api_key_box],
            outputs=[
                app_code_out,
                test_code_out,
                test_result_out,
                mcp_trace_out,
                usage_out,
                spec_out,
                app_download,
                test_download,
            ],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=True, debug=True)
