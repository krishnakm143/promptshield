"""PromptShield - a guardrail firewall for LLM apps."""
from __future__ import annotations

__version__ = "0.1.0"

from .agents import ToolCallBlocked, ToolCallGuard, guard_tool, shielded_tool_node  # noqa: E402
from .decorator import ShieldBlocked, shield  # noqa: E402
from .engine import Shield  # noqa: E402
from .models import Action, ScanResult, Source, ToolCallScanResult  # noqa: E402
from .policy import Policy  # noqa: E402

__all__ = ["Action", "Policy", "ScanResult", "Shield", "ShieldBlocked", "Source", "ToolCallBlocked", "ToolCallGuard",
           "ToolCallScanResult", "__version__", "guard_tool", "shield", "shielded_tool_node"]
