"""End-to-end tests. Run from the project folder: python -m unittest -v

The MCP servers are the real ones, started as subprocesses over stdio. Only the
LLM, the embeddings and the keyboard are faked, so no API key is needed.
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
SERVER = PROJECT / "filesystem_mcp_server.py"

RESUME = """NAME
{name}
SUMMARY
Developer with {years} years of experience.
SKILLS
{skills}
EXPERIENCE
Built things – naïvely at first.
"""
JD = "TITLE: Backend Developer\nREQUIRED_SKILLS: Python, SQL\nEXPERIENCE_REQUIRED: 5+ years\n"


class TempRoot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name).resolve()
        self.root = self.temp / "resumes"
        self.root.mkdir()
        self.write("jd.txt", JD)
        self.write("ada.txt", RESUME.format(name="Ada Example", years=8, skills="Python, SQL"))
        self.write("bob smith.txt", RESUME.format(name="Bob Smith", years=6, skills="Java"))

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    @asynccontextmanager
    async def connect(self, on_message=None, **env):
        params = StdioServerParameters(
            command=sys.executable, args=[str(SERVER)], env={"FS_MCP_ROOT": str(self.root), **env})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, message_handler=on_message) as session:
                self.init = await session.initialize()
                yield session


class ServerTests(TempRoot):
    async def test_discovery(self):
        async with self.connect() as s:
            self.assertTrue(self.init.capabilities.resources.listChanged)
            self.assertEqual({t.name for t in (await s.list_tools()).tools}, {
                "read_file", "list_files", "write_file", "search_in_file", "watch_directory", "batch_process"})
            uris = {str(r.uri) for r in (await s.list_resources()).resources}
            self.assertEqual(uris, {"resumes://list", "config://server", "resumes://jd.txt",
                                    "resumes://ada.txt", "resumes://bob%20smith.txt"})
            templates = {t.uriTemplate for t in (await s.list_resource_templates()).resourceTemplates}
            self.assertEqual(templates, {"resumes://{filename}", "search://{filename}/{keyword}"})
            for uri in uris:
                self.assertTrue((await s.read_resource(uri)).contents[0].text)
            self.assertIn("naïvely", (await s.read_resource("resumes://ada.txt")).contents[0].text)
            found = json.loads((await s.read_resource("search://ada.txt/python")).contents[0].text)
            self.assertEqual(found["count"], 1)

    async def test_resource_errors_are_jsonrpc_errors(self):
        self.write("notes.exe", "x")
        async with self.connect() as s:
            for uri, code in [("resumes://nope.txt", -32002), ("bogus://x", -32002),
                              ("resumes://notes.exe", -32602),
                              ("resumes://..%2F..%2Fsecret.txt", -32602)]:
                with self.subTest(uri), self.assertRaises(McpError) as caught:
                    await s.read_resource(uri)
                self.assertEqual(caught.exception.error.code, code)

    async def test_tool_errors_have_status_codes(self):
        self.write("notes.exe", "x")
        self.write("big.txt", "x" * 3000)
        self.write("broken.pdf", "not a pdf")
        (self.temp / "secret.txt").write_text("secret")
        async with self.connect(FS_MCP_MAX_FILE_SIZE="2000", FS_MCP_MAX_BATCH_SIZE="2") as s:
            for tool, args, status in [
                ("read_file", {"text_file": "nope.txt"}, 404),
                ("read_file", {"text_file": "../secret.txt"}, 403),
                ("read_file", {"text_file": str(self.temp / "secret.txt")}, 403),
                ("read_file", {"text_file": "notes.exe"}, 415),
                ("read_file", {"text_file": "big.txt"}, 413),
                ("read_file", {"text_file": "broken.pdf"}, 422),
                ("list_files", {"directory": "nope"}, 404),
                ("write_file", {"filepath": "../out.txt", "content": "x"}, 403),
                ("write_file", {"filepath": "run.py", "content": "x"}, 415),
                ("search_in_file", {"filepath": "ada.txt", "keyword": ""}, 400),
                ("watch_directory", {"directory": "nope"}, 404),
                ("watch_directory", {"timeout_seconds": -1}, 400),
                ("batch_process", {}, 400),
                ("batch_process", {"filenames": ["a", "b", "c"]}, 413),
            ]:
                with self.subTest(tool=tool, args=args):
                    result = await s.call_tool(tool, args)
                    self.assertTrue(result.isError)
                    self.assertEqual(result.structuredContent["status"], status)
            with self.assertRaises(McpError) as caught:
                await s.call_tool("no_such_tool", {})
            self.assertEqual(caught.exception.error.code, -32602)

    async def test_read_list_write_search(self):
        async with self.connect() as s:
            r = (await s.call_tool("write_file", {"filepath": "sub/new.txt", "content": "héllo"})).structuredContent
            self.assertEqual((r["status"], r["filepath"]), (201, "sub/new.txt"))
            r = (await s.call_tool("read_file", {"text_file": "sub/new.txt"})).structuredContent
            self.assertEqual(r["content"], "héllo")
            r = (await s.call_tool("list_files", {"directory": ".", "extension": "txt"})).structuredContent
            self.assertEqual([f["name"] for f in r["files"]], ["ada.txt", "bob smith.txt", "jd.txt"])
            r = (await s.call_tool("search_in_file", {"filepath": "ada.txt", "keyword": "PYTHON"})).structuredContent
            self.assertEqual(r["count"], 1)

    async def test_watch_directory(self):
        notifications = []

        async def on_message(message):
            notifications.append(type(getattr(message, "root", message)).__name__)

        async with self.connect(on_message) as s:
            async def watch(**args):
                return (await s.call_tool("watch_directory", args)).structuredContent

            first = await watch()
            self.assertTrue(first["baseline_recorded"])
            self.assertFalse(first["changed"])

            # A waiting call returns as soon as a resume arrives, well before its timeout.
            waiting = asyncio.create_task(watch(timeout_seconds=30, poll_interval=0.1))
            await asyncio.sleep(0.5)
            self.assertFalse(waiting.done())
            self.write("cat.txt", "x")
            result = await asyncio.wait_for(waiting, 10)
            self.assertEqual(result["new_files"], ["cat.txt"])
            self.assertIn("ResourceListChangedNotification", notifications)

            self.write("cat.txt", "changed")
            (self.root / "ada.txt").unlink()
            result = await watch()
            self.assertEqual((result["modified_files"], result["removed_files"]), (["cat.txt"], ["ada.txt"]))
            self.assertFalse((await watch(timeout_seconds=0.2, poll_interval=0.1))["changed"])

    async def test_batch_process(self):
        progress = []

        async def on_progress(done, total, message):
            progress.append((done, total))

        async with self.connect() as s:
            r = (await s.call_tool("batch_process", {"filenames": ["ada.txt", "nope.txt", "../x.txt", "ada.txt"]},
                                   progress_callback=on_progress)).structuredContent
            self.assertEqual((r["status"], r["total"], r["succeeded"], r["failed"]), (207, 3, 1, 2))
            self.assertEqual([x["status"] for x in r["results"]], [200, 404, 403])
            self.assertEqual(progress[-1], (3, 3))
            r = (await s.call_tool("batch_process", {
                "directory": ".", "keyword": "python", "include_content": False})).structuredContent
            self.assertEqual({x["filename"]: x["count"] for x in r["results"]},
                             {"ada.txt": 1, "bob smith.txt": 0, "jd.txt": 1})
            self.assertNotIn("content", r["results"][0])

    def test_raw_json_rpc(self):
        """Speak JSON-RPC 2.0 by hand, without the SDK's client."""
        with subprocess.Popen([sys.executable, str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env={**os.environ, "FS_MCP_ROOT": str(self.root)}, encoding="utf-8") as p:
            def send(**message):
                p.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
                p.stdin.flush()

            send(id=1, method="initialize", params={
                "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "raw", "version": "1"}})
            reply = json.loads(p.stdout.readline())
            self.assertEqual((reply["jsonrpc"], reply["id"]), ("2.0", 1))
            self.assertEqual(reply["result"]["serverInfo"]["name"], "filesystem")
            send(method="notifications/initialized")
            send(id="two", method="resources/read", params={"uri": "resumes://nope.txt"})
            reply = json.loads(p.stdout.readline())
            self.assertEqual((reply["id"], reply["error"]["code"]), ("two", -32002))
            self.assertNotIn("result", reply)
            p.stdin.close()


def fake_embed(texts, input_type):
    words = ["python", "sql", "java", "developer"]
    return [[1.0] + [float(w in t.lower()) for w in words] for t in texts]


class AgentTests(TempRoot):
    async def test_agent_workflow(self):
        from langchain_mcp_adapters.client import MultiServerMCPClient
        import chromadb
        import matching_agent as agent
        from rag_engine import job_matcher, resume_rag

        prompts = []
        replies = iter([
            "compare the candidates",
            "java instead",
            "done",
        ])

        def fake_llm(prompt):
            prompts.append(prompt)
            if "Analyze this job description" in prompt:
                return '```json\n{"must_have_skills": ["Python", "SQL"], "nice_to_have_skills": [], "min_years_experience": 5}\n```'
            if "current job requirements" in prompt:
                return '{"must_have_skills": ["Java"], "nice_to_have_skills": [], "min_years_experience": 5}'
            if "Classify the user" in prompt:
                return "compare" if "compare the" in prompt.split("User message")[1] else "refine_requirements"
            if "final hiring recommendation" in prompt:
                return '{"recommendation": "hire", "confidence": "high", "justification": "Good fit"}'
            return "A sufficiently long report about this candidate."

        def fake_input(prompt):
            reply = next(replies)
            if reply == "java instead":  # a resume arrives while the agent is running
                self.write("cat.txt", RESUME.format(name="Cat Jones", years=9, skills="Java"))
            return reply

        collection = chromadb.EphemeralClient().get_or_create_collection("test", metadata={"hnsw:space": "cosine"})
        client = MultiServerMCPClient({
            "filesystem": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)],
                           "env": {"FS_MCP_ROOT": str(self.root)}},
            "candidate_db": {"transport": "stdio", "command": sys.executable,
                             "args": [str(PROJECT / "candidate_db_mcp_server.py")],
                             "env": {"CANDIDATE_DB_PATH": str(self.temp / "test.db")}},
        })
        with (mock.patch.object(agent, "mcp_client", client), mock.patch.object(agent, "call_llm", fake_llm),
              mock.patch.object(resume_rag, "embed", fake_embed), mock.patch.object(job_matcher, "embed", fake_embed),
              mock.patch.object(resume_rag, "get_collection", lambda: collection),
              mock.patch.object(job_matcher, "get_collection", lambda: collection),
              mock.patch("builtins.input", fake_input)):
            state = await agent.run_agent("jd.txt")

            names = [c["candidate_name"] for c in state["candidate_shortlist"]]
            # The refined requirement re-ranked, and the resume added mid-run was found.
            self.assertEqual(names[-1], "Ada Example")
            self.assertEqual(set(names), {"Ada Example", "Bob Smith", "Cat Jones"})
            # The second round saw the first round's results, through the database server.
            history = {c["candidate_name"]: c["history"] for c in state["candidate_shortlist"]}
            self.assertEqual(len(history["Ada Example"]), 1)
            self.assertEqual(history["Ada Example"][0]["job_title"], "Backend Developer")
            self.assertEqual(history["Cat Jones"], [])
            self.assertFalse((self.root / "temp_jd.txt").exists())

            with self.assertRaisesRegex(agent.MCPToolError, "404"):
                await agent.run_agent("missing.txt")

    def test_agent_code_has_no_direct_file_access(self):
        for path in [PROJECT / "matching_agent.py", *(PROJECT / "rag_engine").glob("*.py")]:
            source = path.read_text(encoding="utf-8")
            for forbidden in ("file_assistant", "open(", "read_text", "listdir"):
                self.assertNotIn(forbidden, source, path.name)


if __name__ == "__main__":
    unittest.main()
