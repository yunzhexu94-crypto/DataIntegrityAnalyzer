# Course: SWE 270P - Engineering AI Software Systems
# Assignment: Final Project - AI Coder (Multi-Agent System with MCP)
# Group 9 Members & Student IDs:
#   - Yunzhe Xu (22843688)
#   - Bo Huang (96107407)
#   - Zili Feng (72651233)
#   - Shuai Fan (75816524)

"""
usage_tracker.py
Centralized LLM Usage Tracking module.
Tracks API call counts and token consumption (input, output, reasoning, and total tokens)
broken down by each individual agent (ArchitectAgent, CoderAgent, TesterAgent, ReviewerAgent).
Persists usage data to JSON so the MCP server and Gradio UI can query live metrics.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List


class AgentUsageTracker:
    """
    Tracks and aggregates Gemini API call counts and token usage per agent.
    """

    def __init__(self, log_file_path: str = "generated_output/usage_log.json"):
        """
        Initializes the usage tracker and ensures the output directory exists.

        Parameters:
            log_file_path (str): Path to persist per-call and per-agent JSON usage records.
        """
        self.log_file_path = log_file_path
        self.records: List[Dict[str, Any]] = []
        self.agent_stats: Dict[str, Dict[str, int]] = {}
        os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
        self._persist()

    def record_llm_call(self, agent_name: str, model_id: str, purpose: str, response: Any) -> Dict[str, int]:
        """
        Extracts token counts from a Gemini API response's `usage_metadata` field
        and updates both the call log and per-agent cumulative totals.

        Parameters:
            agent_name (str): Name of the agent making the call (e.g., 'ArchitectAgent').
            model_id (str): Gemini model identifier used for the call.
            purpose (str): Short description of the task step.
            response (Any): Response object returned by `client.models.generate_content`.

        Returns:
            Dict[str, int]: Token counts for this single call.
        """
        input_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        total_tokens = 0

        # Extract official usage_metadata fields from Google GenAI SDK response
        if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
            meta = response.usage_metadata
            input_tokens = getattr(meta, "prompt_token_count", 0) or 0
            output_tokens = getattr(meta, "candidates_token_count", 0) or 0
            reasoning_tokens = getattr(meta, "thoughts_token_count", 0) or 0
            total_tokens = getattr(meta, "total_token_count", 0) or (
                input_tokens + output_tokens + reasoning_tokens
            )

        # Initialize agent bucket if this is the agent's first call
        if agent_name not in self.agent_stats:
            self.agent_stats[agent_name] = {
                "api_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
            }

        # Accumulate per-agent statistics
        stats = self.agent_stats[agent_name]
        stats["api_calls"] += 1
        stats["input_tokens"] += input_tokens
        stats["output_tokens"] += output_tokens
        stats["reasoning_tokens"] += reasoning_tokens
        stats["total_tokens"] += total_tokens

        # Append chronological call entry
        entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "agent": agent_name,
            "model_id": model_id,
            "purpose": purpose,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }
        self.records.append(entry)
        self._persist()

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }

    def get_totals(self) -> Dict[str, int]:
        """
        Computes grand totals across all agents.

        Returns:
            Dict[str, int]: Total API calls and token counts across the entire pipeline.
        """
        return {
            "api_calls": sum(s["api_calls"] for s in self.agent_stats.values()),
            "input_tokens": sum(s["input_tokens"] for s in self.agent_stats.values()),
            "output_tokens": sum(s["output_tokens"] for s in self.agent_stats.values()),
            "reasoning_tokens": sum(s["reasoning_tokens"] for s in self.agent_stats.values()),
            "total_tokens": sum(s["total_tokens"] for s in self.agent_stats.values()),
        }

    def format_markdown_report(self) -> str:
        """
        Formats a clean Markdown report showing both per-agent breakdown
        and per-call chronological logs for UI display and demo presentation.

        Returns:
            str: Formatted Markdown report.
        """
        if not self.records:
            return "No LLM API calls recorded yet. Run the Multi-Agent pipeline to see per-agent token usage."

        totals = self.get_totals()
        lines = [
            "### LLM Usage Tracking Report (Per-Agent Breakdown)",
            f"- **Total API Calls:** `{totals['api_calls']}`",
            f"- **Total Input Tokens:** `{totals['input_tokens']:,}`",
            f"- **Total Output Tokens:** `{totals['output_tokens']:,}`",
            f"- **Total Reasoning Tokens:** `{totals['reasoning_tokens']:,}`",
            f"- **Grand Total Tokens:** `{totals['total_tokens']:,}`\n",
            "#### Breakdown by Agent",
            "| Agent | API Calls | Input Tokens | Output Tokens | Reasoning Tokens | Total Tokens |",
            "|---|---|---|---|---|---|",
        ]

        for agent_name, s in self.agent_stats.items():
            lines.append(
                f"| **{agent_name}** | {s['api_calls']} | {s['input_tokens']:,} | "
                f"{s['output_tokens']:,} | {s['reasoning_tokens']:,} | **{s['total_tokens']:,}** |"
            )

        lines.extend([
            "\n#### Chronological API Call Log",
            "| # | Time | Agent | Step / Purpose | Input | Output | Reasoning | Total |",
            "|---|---|---|---|---|---|---|---|",
        ])

        for idx, rec in enumerate(self.records, 1):
            lines.append(
                f"| {idx} | {rec['timestamp']} | {rec['agent']} | {rec['purpose']} | "
                f"{rec['input_tokens']:,} | {rec['output_tokens']:,} | {rec['reasoning_tokens']:,} | {rec['total_tokens']:,} |"
            )

        return "\n".join(lines)

    def reset(self) -> None:
        """
        Resets all tracked records and agent statistics.
        """
        self.records.clear()
        self.agent_stats.clear()
        self._persist()

    def _persist(self) -> None:
        """
        Writes current usage statistics and call logs to `self.log_file_path`
        so external MCP tools can read the latest metrics.
        """
        payload = {
            "totals": self.get_totals(),
            "by_agent": self.agent_stats,
            "records": self.records,
        }
        os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
        with open(self.log_file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
