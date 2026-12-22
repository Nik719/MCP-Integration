"""Filesystem MCP server: the Milestone 1 file tools, served over JSON-RPC 2.0.

Tools      read_file, list_files, write_file, search_in_file,
           watch_directory, batch_process
Resources  resumes://list, resumes://{filename}, search://{filename}/{keyword},
           config://server

Every path is resolved inside one sandboxed root directory. Failed tool calls
come back with isError=true plus {success, status, code, error}; failed resource
reads come back as JSON-RPC errors.
"""
import functools
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import anyio
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.lowlevel.server import NotificationOptions
from mcp.shared.exceptions import McpError
from mcp.types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    CallToolRequest,
    CallToolResult,
    ErrorData,
    Resource,
    TextContent,
)

try:
    import pypdf
except ImportError:
    pypdf = None
try:
    import docx
except ImportError:
    docx = None

logger = logging.getLogger("filesystem_mcp_server")

RESOURCE_NOT_FOUND = -32002  # code the MCP specification assigns to missing resources
MAX_WATCH_SECONDS = 300


# --- Errors ---------------------------------------------------------------

class FileToolError(Exception):
    """An expected failure, with an HTTP-style status and a stable error code."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code

    def as_dict(self) -> dict[str, Any]:
        return {"success": False, "status": self.status, "code": self.code, "error": str(self)}


# --- Configuration --------------------------------------------------------

def _parse_extensions(raw: str) -> tuple[str, ...]:
    return tuple(sorted({normalize_extension(e.strip()) for e in raw.split(",") if e.strip()}))


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise SystemExit(f"{name} must be a positive whole number, got {raw!r}")
    return value


def normalize_extension(ext: str | None) -> str | None:
    if not ext:
        return None
    return (ext if ext.startswith(".") else "." + ext).lower()


@dataclass(frozen=True)
class ServerConfig:
    root: str
    max_file_size_bytes: int
    allowed_extensions: tuple[str, ...]
    writable_extensions: tuple[str, ...]
    max_batch_size: int
    batch_workers: int

    @classmethod
    def from_env(cls) -> "ServerConfig":
        default_root = Path(__file__).resolve().parent / "resumes"
        root = Path(os.environ.get("FS_MCP_ROOT") or default_root).resolve()
        if not root.is_dir():
            raise SystemExit(f"FS_MCP_ROOT is not a directory: {root}")
        return cls(
            root=str(root),
            max_file_size_bytes=_positive_int("FS_MCP_MAX_FILE_SIZE", 5 * 1024 * 1024),
            allowed_extensions=_parse_extensions(
                os.environ.get("FS_MCP_ALLOWED_EXTENSIONS", ".txt,.pdf,.docx")),
            writable_extensions=_parse_extensions(
                os.environ.get("FS_MCP_WRITABLE_EXTENSIONS", ".txt,.md,.json,.csv")),
            max_batch_size=_positive_int("FS_MCP_MAX_BATCH_SIZE", 100),
            batch_workers=_positive_int("FS_MCP_BATCH_WORKERS", 8),
        )


CONFIG = ServerConfig.from_env()
ROOT = Path(CONFIG.root)


# --- File operations (plain Python, no MCP) -------------------------------

def resolve_path(path: str) -> Path:
    """Resolve a path inside the sandbox, following symlinks before checking it."""
    try:
        resolved = (ROOT / path).resolve()
    except (OSError, ValueError) as e:
        raise FileToolError(400, "INVALID_PATH", f"Invalid path: {path!r}") from e
    if not resolved.is_relative_to(ROOT):
        raise FileToolError(403, "ACCESS_DENIED", f"Access denied: '{path}' is outside the allowed directory")
    return resolved


def relative_name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _describe(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def _extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        if pypdf is None:
            raise FileToolError(501, "MISSING_DEPENDENCY", "Install pypdf to read .pdf files")
        return "\n".join(page.extract_text() or "" for page in pypdf.PdfReader(path).pages)
    if ext == ".docx":
        if docx is None:
            raise FileToolError(501, "MISSING_DEPENDENCY", "Install python-docx to read .docx files")
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n")


def read_document(name: str) -> dict[str, Any]:
    path = resolve_path(name)
    if not path.is_file():
        raise FileToolError(404, "NOT_FOUND", f"File not found: {name}")
    metadata = _describe(path)
    if metadata["extension"] not in CONFIG.allowed_extensions:
        raise FileToolError(415, "UNSUPPORTED_TYPE",
                            f"Extension '{metadata['extension']}' is not allowed by the server configuration")
    if metadata["size_bytes"] > CONFIG.max_file_size_bytes:
        raise FileToolError(413, "TOO_LARGE",
                            f"File exceeds the maximum allowed size of {CONFIG.max_file_size_bytes} bytes")
    try:
        content = _extract_text(path)
    except FileToolError:
        raise
    except Exception as e:
        raise FileToolError(422, "UNREADABLE", f"Could not read {name}: {e}") from e
    return {"success": True, "status": 200, "content": content, "metadata": metadata}


def list_directory(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    path = resolve_path(directory)
    if not path.is_dir():
        raise FileToolError(404, "NOT_FOUND", f"Directory not found: {directory}")
    wanted = normalize_extension(extension)
    files = []
    for entry in sorted(path.iterdir()):
        if entry.name.startswith(".") or (wanted and entry.suffix.lower() != wanted):
            continue
        try:
            # Skips symlinks out of the sandbox and files deleted while listing.
            if entry.is_file() and entry.resolve().is_relative_to(ROOT):
                files.append({"name": entry.name, "path": relative_name(entry), **_describe(entry)})
        except OSError:
            continue
    return files


def write_document(name: str, content: str) -> dict[str, Any]:
    path = resolve_path(name)
    if path.is_dir():
        raise FileToolError(400, "INVALID_PATH", f"'{name}' is a directory")
    if path.suffix.lower() not in CONFIG.writable_extensions:
        raise FileToolError(415, "UNSUPPORTED_TYPE", f"Writing '{path.suffix}' files is not allowed")
    data = content.encode("utf-8")
    if len(data) > CONFIG.max_file_size_bytes:
        raise FileToolError(413, "TOO_LARGE", "Content exceeds the maximum allowed file size")

    created = not path.exists()
    temp_name = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target, then swap, so readers never see half a file.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", suffix=".tmp", delete=False) as f:
            temp_name = f.name
            f.write(data)
        os.replace(temp_name, path)
    except OSError as e:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)
        raise FileToolError(500, "WRITE_FAILED", f"Could not write {name}: {e.strerror}") from e
    return {
        "success": True,
        "status": 201 if created else 200,
        "filepath": relative_name(path),
        "size_bytes": len(data),
    }


def search_document(name: str, keyword: str) -> dict[str, Any]:
    if not keyword:
        raise FileToolError(400, "INVALID_ARGUMENT", "keyword must not be empty")
    content = read_document(name)["content"]
    haystack, needle = content.lower(), keyword.lower()
    matches = []
    index = haystack.find(needle)
    while index != -1:
        end = index + len(needle)
        matches.append({"position": index, "context": content[max(0, index - 30):end + 30]})
        index = haystack.find(needle, end)
    return {"success": True, "status": 200, "matches": matches, "count": len(matches)}


# --- MCP server -----------------------------------------------------------

class FilesystemMCP(FastMCP):
    """FastMCP, plus one discoverable resource per file and precise JSON-RPC errors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        server = self._mcp_server
        server.create_initialization_options = functools.partial(
            server.create_initialization_options, NotificationOptions(resources_changed=True))

        # The SDK reports an unknown tool as a tool failure; the MCP spec makes
        # it a protocol error, so check the name first.
        run_tool = server.request_handlers[CallToolRequest]

        async def call_tool(request: CallToolRequest):
            if self._tool_manager.get_tool(request.params.name) is None:
                raise McpError(ErrorData(code=INVALID_PARAMS, message=f"Unknown tool: {request.params.name}"))
            return await run_tool(request)

        server.request_handlers[CallToolRequest] = call_tool

    async def list_resources(self) -> list[Resource]:
        files = [
            Resource(
                uri=f"resumes://{quote(f['name'])}",
                name=f["name"],
                description=f"Text of {f['name']}",
                mimeType="text/plain",
                size=f["size_bytes"],
            )
            for f in list_directory(".")
            if f["extension"] in CONFIG.allowed_extensions
        ]
        return await super().list_resources() + files

    async def read_resource(self, uri):
        try:
            return await super().read_resource(uri)
        except Exception as e:
            cause: BaseException | None = e
            while cause and not isinstance(cause, FileToolError):
                cause = cause.__cause__ or cause.__context__
            data = {"uri": str(uri)}
            if cause:
                code = {404: RESOURCE_NOT_FOUND, 500: INTERNAL_ERROR}.get(cause.status, INVALID_PARAMS)
                data |= {"status": cause.status, "code": cause.code}
                raise McpError(ErrorData(code=code, message=str(cause), data=data)) from e
            if str(e).startswith("Unknown resource"):
                raise McpError(ErrorData(code=RESOURCE_NOT_FOUND, message=str(e), data=data)) from e
            logger.exception("Failed to read resource %s", uri)
            raise McpError(ErrorData(code=INTERNAL_ERROR, message="Internal error", data=data)) from e


mcp = FilesystemMCP(
    "filesystem",
    instructions="Read, write, search, watch and batch-process resume files inside one sandboxed directory.",
    log_level="WARNING",
)


def tool(fn):
    """Register an async MCP tool whose failures become isError results with a status."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except FileToolError as e:
            error = e.as_dict()
        except Exception:
            logger.exception("Tool %s failed", fn.__name__)
            error = FileToolError(500, "INTERNAL_ERROR", "Internal server error").as_dict()
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=json.dumps(error))],
            structuredContent=error,
        )

    mcp.tool()(wrapper)
    return wrapper


# --- Resources ---

@mcp.resource("resumes://list", mime_type="text/plain")
def list_resume_resources() -> str:
    """list_files as a resource: one filename per line."""
    return "\n".join(f["name"] for f in list_directory("."))


@mcp.resource("resumes://{filename}", mime_type="text/plain")
def get_resume(filename: str) -> str:
    """read_file as a resource: the text of one .txt, .pdf or .docx file."""
    return read_document(unquote(filename))["content"]


@mcp.resource("search://{filename}/{keyword}", mime_type="application/json")
def search_resource(filename: str, keyword: str) -> str:
    """search_in_file as a resource: keyword matches with context, as JSON."""
    return json.dumps(search_document(unquote(filename), unquote(keyword)), ensure_ascii=False)


@mcp.resource("config://server", mime_type="application/json")
def get_config() -> str:
    """The configuration this server is running with."""
    return json.dumps(asdict(CONFIG), indent=2)


# --- Tools ---

@tool
async def read_file(text_file: str) -> dict[str, Any]:
    """Read a .txt, .pdf, or .docx file and return its content and metadata.

    Args:
        text_file: Path to the file, relative to the server's allowed directory.
    """
    return await anyio.to_thread.run_sync(read_document, text_file)


@tool
async def list_files(directory: str = ".", extension: str | None = None) -> dict[str, Any]:
    """List files in a directory, optionally filtered by extension.

    Args:
        directory: Path to the directory, relative to the server's allowed directory.
        extension: Optional file extension filter, e.g. ".txt" or "pdf".
    """
    files = await anyio.to_thread.run_sync(list_directory, directory, extension)
    return {"success": True, "status": 200, "files": files}


@tool
async def write_file(filepath: str, content: str, ctx: Context) -> dict[str, Any]:
    """Write text content to a file, creating parent folders if needed.

    Args:
        filepath: Path to write to, relative to the server's allowed directory.
        content: Text content to write.
    """
    result = await anyio.to_thread.run_sync(write_document, filepath, content)
    if result["status"] == 201:
        await ctx.session.send_resource_list_changed()
    return result


@tool
async def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """Search for a keyword inside a file and return match positions with context.

    Args:
        filepath: Path to the file, relative to the server's allowed directory.
        keyword: The text to search for (case-insensitive).
    """
    return await anyio.to_thread.run_sync(search_document, filepath, keyword)


# (directory, extension) -> {path: (modified time, size)} as of the last call.
# A stdio server has exactly one client, so this belongs to that client's session.
_snapshots: dict[tuple[str, str | None], dict[str, tuple[str, int]]] = {}


@tool
async def watch_directory(
    ctx: Context,
    directory: str = ".",
    extension: str | None = None,
    timeout_seconds: float = 0,
    poll_interval: float = 0.5,
) -> dict[str, Any]:
    """Report resumes added, modified or removed since the previous call.

    The first call for a directory records a baseline. With timeout_seconds > 0
    the call stays open until something changes or the time runs out, so a
    client can monitor a folder by calling it in a loop.

    Args:
        directory: Directory to watch, relative to the server's allowed directory.
        extension: Only watch this file type. Default: every type the server can read.
        timeout_seconds: How long to wait for a change (0 = check once, max 300).
        poll_interval: Seconds between checks while waiting.
    """
    if not 0 <= timeout_seconds <= MAX_WATCH_SECONDS:
        raise FileToolError(400, "INVALID_ARGUMENT", f"timeout_seconds must be between 0 and {MAX_WATCH_SECONDS}")
    if not 0.05 <= poll_interval <= 60:
        raise FileToolError(400, "INVALID_ARGUMENT", "poll_interval must be between 0.05 and 60")

    def snapshot() -> dict[str, tuple[str, int]]:
        return {
            f["path"]: (f["modified_time"], f["size_bytes"])
            for f in list_directory(directory, extension)
            if f["extension"] in CONFIG.allowed_extensions
        }

    key = (str(resolve_path(directory)), normalize_extension(extension))
    deadline = time.monotonic() + timeout_seconds
    current = await anyio.to_thread.run_sync(snapshot)
    baseline_recorded = key not in _snapshots
    previous = _snapshots.setdefault(key, current)

    while current == previous and (remaining := deadline - time.monotonic()) > 0:
        await anyio.sleep(min(poll_interval, remaining))
        current = await anyio.to_thread.run_sync(snapshot)

    _snapshots[key] = current
    new = sorted(current.keys() - previous.keys())
    removed = sorted(previous.keys() - current.keys())
    modified = sorted(p for p in current.keys() & previous.keys() if current[p] != previous[p])
    if new or removed:
        await ctx.session.send_resource_list_changed()
    return {
        "success": True,
        "status": 200,
        "baseline_recorded": baseline_recorded,
        "changed": bool(new or removed or modified),
        "new_files": new,
        "modified_files": modified,
        "removed_files": removed,
        "total_files": len(current),
    }


@tool
async def batch_process(
    ctx: Context,
    filenames: list[str] | None = None,
    directory: str | None = None,
    extension: str | None = None,
    keyword: str | None = None,
    include_content: bool = True,
) -> dict[str, Any]:
    """Read (and optionally search) many files concurrently in one call.

    Give either filenames or a directory. One bad file does not stop the rest:
    each entry in results has its own success flag and status, in input order.

    Args:
        filenames: File paths, relative to the server's allowed directory.
        directory: Process every readable file in this directory instead.
        extension: With directory, only process this file type.
        keyword: Also return the matches for this keyword in each file.
        include_content: Set false to leave the file text out of the results.
    """
    if (filenames is None) == (directory is None):
        raise FileToolError(400, "INVALID_ARGUMENT", "Give either filenames or directory")
    if filenames is None:
        found = await anyio.to_thread.run_sync(list_directory, directory, extension)
        filenames = [f["path"] for f in found if f["extension"] in CONFIG.allowed_extensions]
    names = list(dict.fromkeys(filenames))
    if len(names) > CONFIG.max_batch_size:
        raise FileToolError(413, "BATCH_TOO_LARGE",
                            f"{len(names)} files requested; the limit is {CONFIG.max_batch_size} per call")

    def process(name: str) -> dict[str, Any]:
        try:
            result = read_document(name)
            if keyword:
                found = search_document(name, keyword)
                result |= {"matches": found["matches"], "count": found["count"]}
            if not include_content:
                del result["content"]
        except FileToolError as e:
            result = e.as_dict()
        except Exception:
            logger.exception("batch_process failed on %s", name)
            result = FileToolError(500, "INTERNAL_ERROR", "Internal server error").as_dict()
        return {"filename": name, **result}

    results: list[dict[str, Any]] = [{} for _ in names]
    limiter = anyio.CapacityLimiter(CONFIG.batch_workers)
    done = 0

    async def worker(i: int, name: str) -> None:
        nonlocal done
        results[i] = await anyio.to_thread.run_sync(process, name, limiter=limiter)
        done += 1
        await ctx.report_progress(done, len(names))

    async with anyio.create_task_group() as tg:
        for i, name in enumerate(names):
            tg.start_soon(worker, i, name)

    succeeded = sum(r["success"] for r in results)
    return {
        "success": True,
        "status": 200 if succeeded == len(names) else 207,  # 207 = mixed results
        "total": len(names),
        "succeeded": succeeded,
        "failed": len(names) - succeeded,
        "results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    mcp.run(transport="stdio")
