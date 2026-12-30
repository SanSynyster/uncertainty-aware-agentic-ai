"""Allowlisted typed tool registry."""

from __future__ import annotations

from typing import Protocol

from .contracts import ExecutionContext, ToolContract, ToolFailure, ToolResult


class Tool(Protocol):
    contract: ToolContract

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        ...


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        name = tool.contract.name
        if not name or name in self._tools:
            raise ValueError(f"Tool name unavailable: {name!r}")
        if not tool.contract.read_only:
            raise ValueError("Only read-only tools are permitted in the initial core")
        self._tools[name] = tool

    def contract(self, name: str) -> ToolContract:
        try:
            return self._tools[name].contract
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    def invoke(
        self, name: str, arguments: dict[str, object], context: ExecutionContext
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                payload={},
                failure=ToolFailure("unknown_tool", "Tool is not allowlisted", retryable=False),
            )
        if context.labels_allowed:
            return ToolResult(
                tool_name=name,
                payload={},
                failure=ToolFailure("invalid_context", "Evidence tools cannot receive labels", False),
            )
        return tool.invoke(arguments, context)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))
