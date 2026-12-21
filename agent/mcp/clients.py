"""Official MCP Python Client Helpers for `mcp-toolbox` and `dbt-mcp` (EDD v2.1)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _resolve_dbt_executable() -> str:
    scripts_dir = Path(sys.executable).parent
    for name in ("dbt.exe", "dbt"):
        candidate = scripts_dir / name
        if candidate.exists():
            return str(candidate)
    return shutil.which("dbt") or "dbt"


def _build_dbt_mcp_params() -> StdioServerParameters:
    dbt_dir = str((ROOT_DIR / "dbt").resolve())
    env = dict(os.environ)
    env.update(
        {
            "DBT_PROJECT_DIR": dbt_dir,
            "DBT_PROFILES_DIR": dbt_dir,
            "DBT_PATH": _resolve_dbt_executable(),
            "DISABLE_DBT_CLI": "false",
            "DISABLE_SEMANTIC_LAYER": "true",
            "DISABLE_DISCOVERY": "true",
            "DISABLE_ADMIN_API": "true",
            "DISABLE_SQL": "true",
        }
    )
    return StdioServerParameters(command="uvx", args=["dbt-mcp"], env=env)


def _extract_tool_content(result: Any) -> Any:
    items: list[Any] = []
    for content in getattr(result, "content", []) or []:
        text = getattr(content, "text", None)
        if text is not None:
            try:
                items.append(json.loads(text))
            except Exception:
                items.append(text)
    if len(items) == 1:
        return items[0]
    return items


async def list_toolbox_tools_async(url: Optional[str] = None) -> list[dict[str, str]]:
    endpoint = url or os.getenv("MCP_TOOLBOX_URL", "http://localhost:5000/mcp")
    async with streamable_http_client(endpoint) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            resp = await session.list_tools()
            return [{"name": t.name, "description": t.description or ""} for t in resp.tools]


async def call_toolbox_tool_async(
    name: str,
    arguments: Optional[dict[str, Any]] = None,
    url: Optional[str] = None,
) -> Any:
    endpoint = url or os.getenv("MCP_TOOLBOX_URL", "http://localhost:5000/mcp")
    async with streamable_http_client(endpoint) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments or {})
            return _extract_tool_content(result)


async def list_dbt_mcp_tools_async() -> list[dict[str, str]]:
    params = _build_dbt_mcp_params()
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            resp = await session.list_tools()
            return [{"name": t.name, "description": t.description or ""} for t in resp.tools]


def list_toolbox_tools(url: Optional[str] = None) -> list[dict[str, str]]:
    return asyncio.run(list_toolbox_tools_async(url=url))


def call_toolbox_tool(
    name: str,
    arguments: Optional[dict[str, Any]] = None,
    url: Optional[str] = None,
) -> Any:
    return asyncio.run(call_toolbox_tool_async(name=name, arguments=arguments, url=url))


def list_dbt_mcp_tools() -> list[dict[str, str]]:
    return asyncio.run(list_dbt_mcp_tools_async())
