"""Native Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for external AI agents."""
from .server import OpenOctoMCPServer, serve_stdio

__all__ = ["OpenOctoMCPServer", "serve_stdio"]
