"""Resume matching agent (LangGraph).

The agent has no file access of its own. It is an MCP client of two servers:
  filesystem    reads job descriptions and resumes, watches for new resumes
  candidate_db  remembers earlier screening results
"""
import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import TypedDict, List, Dict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from mcp import ClientSession
from mcp.shared.exceptions import McpError

from llm_config import call_llm, chat_client
from rag_engine.job_matcher import match_resumes_to_job
from rag_engine.resume_rag import index_resumes, indexed_files, remove_resumes

PROJECT_DIR = Path(__file__).resolve().parent
READ_BATCH_SIZE = 25


def server_connection(script: str, env_prefix: str) -> dict:
    """Launch settings for one of our stdio servers. MCP does not pass environment
    variables on by default, so forward the ones that configure this server."""
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(PROJECT_DIR / script)],
        "env": {k: v for k, v in os.environ.items() if k.startswith(env_prefix)},
    }


mcp_client = MultiServerMCPClient({
    "filesystem": server_connection("filesystem_mcp_server.py", "FS_MCP_"),
    "candidate_db": server_connection("candidate_db_mcp_server.py", "CANDIDATE_DB_"),
})

# One open session per server for the whole run. watch_directory compares each
# call with the previous one, so its server process has to stay alive between calls.
sessions: Dict[str, ClientSession] = {}


class MCPToolError(RuntimeError):
    """An MCP tool call that failed."""


async def call_tool(server: str, name: str, **arguments) -> dict:
    """Call an MCP tool and return its structured result, raising MCPToolError on failure."""
    try:
        result = await sessions[server].call_tool(name, arguments)
    except McpError as e:
        raise MCPToolError(f"{name}: {e.error.message} (JSON-RPC error {e.error.code})") from e
    if result.isError:
        details = result.structuredContent or {}
        message = details.get("error") or (result.content[0].text if result.content else "unknown error")
        raise MCPToolError(f"{name}: {message} (status {details.get('status', 'unknown')})")
    return result.structuredContent


async def discover_servers():
    """Print what each connected server offers."""
    for server, session in sessions.items():
        tools = (await session.list_tools()).tools
        resources = (await session.list_resources()).resources
        print(f"[mcp] {server}: tools {[t.name for t in tools]}, {len(resources)} resources")


def strip_json_fence(text):
    """
    Removes markdown code fences (```json ... ``` or ``` ... ```) that LLMs
    sometimes wrap JSON responses in, despite instructions not to.
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]  # drop the opening ```json or ``` line
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]  # drop the closing ```
        text = "\n".join(lines)
    return text.strip()

class AgentState(TypedDict):
    conversation_history: List[Dict]
    job_description: str
    requirements: Dict
    candidate_shortlist: List[Dict]
    last_user_message: str
    next_action: str

async def parse_jd(state: AgentState) -> AgentState:
    """
    Reads the JD from the last user message. If it looks like a file name, read it
    via the MCP filesystem server; otherwise treat the message itself as the JD text.
    """
    user_input = state["last_user_message"]

    if user_input.lower().endswith((".txt", ".pdf", ".docx")):
        jd_text = (await call_tool("filesystem", "read_file", text_file=user_input))["content"]
    else:
        jd_text = user_input

    print(f"[parse_jd] Loaded JD ({len(jd_text)} chars)")
    return {"job_description": jd_text}

def extract_requirements(state: AgentState) -> AgentState:
    """
    First run: extracts requirements from the JD text.
    Subsequent runs (refinement): adjusts existing requirements based on user feedback,
    preserving any fields the user didn't ask to change.
    """
    existing_requirements = state.get("requirements", {})
    user_feedback = state.get("last_user_message", "")

    if not existing_requirements:
        prompt = f"""Analyze this job description and extract ONLY the skills/technologies explicitly 
        listed in a "REQUIRED_SKILLS" or similar skills section — not general responsibilities, domain 
        knowledge, or soft requirements mentioned in prose. Return as JSON with this exact structure:
        {{
        "must_have_skills": ["skill1", "skill2"],
        "nice_to_have_skills": ["skill1", "skill2"],
        "min_years_experience": <integer>
        }}

        Job description:
        {state['job_description']}

        Return ONLY the JSON, no other text."""
    else:
        prompt = f"""Here are the current job requirements:
{json.dumps(existing_requirements)}

The user just said: "{user_feedback}"

Update ONLY the fields the user is explicitly asking to change. Keep every other field 
EXACTLY as it currently is — do not remove or empty out skills the user didn't mention.

Return the full updated JSON with this exact structure:
{{
  "must_have_skills": [...],
  "nice_to_have_skills": [...],
  "min_years_experience": <integer>
}}

Return ONLY the JSON, no other text."""

    response = call_llm(prompt)
    response = strip_json_fence(response)

    try:
        requirements = json.loads(response)
        if existing_requirements:
            for key in ["must_have_skills", "nice_to_have_skills"]:
                if not requirements.get(key) and existing_requirements.get(key):
                    print(f"[extract_requirements] '{key}' was unexpectedly emptied — restoring previous value")
                    requirements[key] = existing_requirements[key]
    except json.JSONDecodeError:
        print(f"[extract_requirements] Failed to parse LLM response as JSON: {response}")
        requirements = existing_requirements if existing_requirements else {
            "must_have_skills": [], "nice_to_have_skills": [], "min_years_experience": 0
        }

    print(f"[extract_requirements] {requirements}")
    return {"requirements": requirements}

async def sync_resume_index():
    """Bring the resume index up to date with the resumes folder, through MCP."""
    listing = await call_tool("filesystem", "list_files", directory=".")
    on_disk = {f["path"]: f["modified_time"] for f in listing["files"]
               if f["extension"] in (".txt", ".pdf", ".docx")}
    known = indexed_files()

    remove_resumes(known.keys() - on_disk.keys())

    changed = [path for path, modified in on_disk.items() if known.get(path) != modified]
    documents = []
    for start in range(0, len(changed), READ_BATCH_SIZE):
        batch = await call_tool("filesystem", "batch_process", filenames=changed[start:start + READ_BATCH_SIZE])
        for r in batch["results"]:
            if r["success"]:
                documents.append({"filepath": r["filename"], "content": r["content"],
                                  "modified_time": r["metadata"]["modified_time"]})
            else:
                print(f"[sync_resume_index] Skipping {r['filename']}: {r['error']}")

    indexed = index_resumes(documents)
    print(f"[sync_resume_index] {len(indexed)} resumes added or updated")


async def search_resumes(state: AgentState) -> AgentState:
    """
    Picks up any new resumes through the MCP server, then runs the RAG search
    with the JD text and requirements already stored in state.
    """
    changes = await call_tool("filesystem", "watch_directory", directory=".")
    if changes["changed"]:
        print(f"[search_resumes] Resumes folder changed: new {changes['new_files']}, "
              f"modified {changes['modified_files']}, removed {changes['removed_files']}")
    if changes["baseline_recorded"] or changes["changed"]:
        await sync_resume_index()

    result = match_resumes_to_job(state["job_description"], state["requirements"], top_k=10)

    print(f"[search_resumes] Found {len(result['top_matches'])} candidates")
    return {"candidate_shortlist": result["top_matches"]}

async def load_history(state: AgentState) -> AgentState:
    """Looks up each candidate's earlier screenings in the candidate database server."""
    shortlist = state["candidate_shortlist"]
    try:
        result = await call_tool("candidate_db", "get_candidate_history",
                                 candidate_names=[c["candidate_name"] for c in shortlist])
        history = result["history"]
    except MCPToolError as e:
        print(f"[load_history] Continuing without history: {e}")
        history = {}

    for candidate in shortlist:
        candidate["history"] = history.get(candidate["candidate_name"], [])
    print(f"[load_history] {sum(bool(c['history']) for c in shortlist)} candidates were screened before")
    return {"candidate_shortlist": shortlist}

async def save_results(state: AgentState) -> AgentState:
    """Saves this round's verdicts to the candidate database server."""
    candidates = [
        {
            "candidate_name": c["candidate_name"],
            "match_score": c["match_score"],
            "recommendation": str(c["final_verdict"].get("recommendation", "unknown")),
        }
        for c in state["candidate_shortlist"] if "final_verdict" in c
    ]
    title = re.search(r"TITLE:?\s*(.+)", state["job_description"])
    try:
        result = await call_tool("candidate_db", "save_screening", candidates=candidates,
                                 job_title=title.group(1).strip() if title else "Untitled role")
        print(f"[save_results] Saved {result['saved']} results")
    except MCPToolError as e:
        print(f"[save_results] Results were not saved: {e}")
    return {}

def generate_report(state: AgentState) -> AgentState:
    requirements = state["requirements"]
    must_have = requirements.get("must_have_skills", [])
    shortlist = state["candidate_shortlist"]

    for candidate in shortlist:
        matched = candidate.get("matched_skills", [])
        missing = [s for s in must_have if s not in matched]

        prompt = f"""A candidate named {candidate['candidate_name']} scored {candidate['match_score']}/100 
        for a job requiring these must-have skills: {must_have}.
        They matched: {matched}.
        They are missing: {missing}.
        Relevant resume excerpts: {candidate['relevant_excerpts']}
        Earlier screenings on record: {candidate['history'] or 'none'}

        Write a short report (3-4 sentences) covering:
        1. Their key strengths for this role
        2. Any gaps versus requirements
        3. If they're borderline (score 50-75), one specific improvement suggestion

        Be concise and specific."""

        report = call_llm(prompt)

        if not report or len(report.strip()) < 30 or "safety" in report.lower()[:20]:
            print(f"[generate_report] Suspicious response for {candidate['candidate_name']}, retrying: {report!r}")
            report = call_llm(prompt)

        candidate["detailed_report"] = report
        print(f"[generate_report] Report generated for {candidate['candidate_name']}")

    return {"candidate_shortlist": shortlist}

async def human_feedback(state: AgentState) -> AgentState:
    """
    Gets the next user message and classifies intent using the LLM.
    Stores the classification in next_action for the conditional edge to read.
    """
    # In a thread, so waiting for the user does not freeze the MCP connections.
    user_input = await asyncio.to_thread(input, "\nYour turn (or type 'done' to finish): ")

    state["conversation_history"].append({"role": "user", "content": user_input})

    if user_input.strip().lower() == "done":
        return {"last_user_message": user_input, "next_action": "end"}

    prompt = f"""Classify the user's intent into exactly ONE of these categories:
    - refine_requirements: they want to change job requirements (skills, years, etc.)
    - research: they want a new/broader candidate search
    - compare: they want to compare specific candidates side by side
    - interview_questions: they want interview questions for a candidate
    - explain: they're asking why one candidate ranked higher/lower than another
    - end: they're satisfied and done

    User message: "{user_input}"

    Respond with ONLY the category name, nothing else."""

    classification = call_llm(prompt).strip().lower()

    valid_actions = ["refine_requirements", "research", "compare", "interview_questions", "explain", "end"]
    if classification not in valid_actions:
        print(f"[human_feedback] Unrecognized classification '{classification}', defaulting to 'explain'")
        classification = "explain"

    print(f"[human_feedback] Classified as: {classification}")
    return {"last_user_message": user_input, "next_action": classification}

def compare_candidates(state: AgentState) -> AgentState:
    """
    Head-to-head comparison of specific candidates the user names,
    or the top 3 if none are specified.
    """
    user_msg = state["last_user_message"]
    shortlist = state["candidate_shortlist"]

    mentioned = [c for c in shortlist if c["candidate_name"].split()[0].lower() in user_msg.lower()]
    candidates_to_compare = mentioned if len(mentioned) >= 2 else shortlist[:3]

    comparison_data = "\n\n".join([
        f"{c['candidate_name']} (score: {c['match_score']}): {c['detailed_report']}"
        for c in candidates_to_compare
    ])

    prompt = f"""Compare these candidates head-to-head for the role. Highlight key differences 
    in skills, experience, and overall fit. Be specific and concise (4-6 sentences).

{comparison_data}"""

    comparison_result = call_llm(prompt)
    print(f"[compare_candidates] Compared {len(candidates_to_compare)} candidates")

    state["conversation_history"].append({"role": "assistant", "content": comparison_result})
    print(f"\n{comparison_result}\n")

    return {"conversation_history": state["conversation_history"]}

def generate_interview_questions(state: AgentState) -> AgentState:
    """
    Generates screening questions tailored to a specific candidate's gaps/strengths.
    """
    user_msg = state["last_user_message"]
    shortlist = state["candidate_shortlist"]

    if not shortlist:
        print("\nNo candidates match, so there is nobody to write questions for.\n")
        return {}

    mentioned = [c for c in shortlist if c["candidate_name"].split()[0].lower() in user_msg.lower()]
    candidate = mentioned[0] if mentioned else shortlist[0]

    prompt = f"""Generate 5 screening interview questions for this candidate, based on their 
    background and the role's requirements. Include a mix of: verifying their claimed skills, 
    probing any gaps, and assessing depth of experience.

    Candidate: {candidate['candidate_name']}
    Report: {candidate['detailed_report']}
    Must-have skills for role: {state['requirements'].get('must_have_skills', [])}

Format as a numbered list."""

    questions = call_llm(prompt)
    print(f"[generate_interview_questions] Generated for {candidate['candidate_name']}")

    state["conversation_history"].append({"role": "assistant", "content": questions})
    print(f"\n{questions}\n")

    return {"conversation_history": state["conversation_history"]}

def explain_ranking(state: AgentState) -> AgentState:
    """
    Answers free-form questions about why candidates ranked the way they did,
    using the existing shortlist and reports as context.
    """
    user_msg = state["last_user_message"]
    shortlist = state["candidate_shortlist"]

    context = "\n\n".join([
        f"{c['candidate_name']} (score: {c['match_score']}, matched skills: {c['matched_skills']}): {c['detailed_report']}"
        for c in shortlist
    ])

    prompt = f"""Given this candidate shortlist and their reports, answer the user's question 
    clearly and specifically, referencing actual scores and skills.

    Candidates:
    {context}

    User's question: "{user_msg}"
    """

    answer = call_llm(prompt)
    print(f"[explain_ranking] Answered question")

    state["conversation_history"].append({"role": "assistant", "content": answer})
    print(f"\n{answer}\n")

    return {"conversation_history": state["conversation_history"]}

def final_recommendation(state: AgentState) -> AgentState:
    """
    Round 3 of screening: produces a definitive hire/no-hire recommendation
    for each top candidate, based on their score and detailed report.
    """
    shortlist = state["candidate_shortlist"]
    requirements = state["requirements"]

    top_candidates = shortlist[:5]

    for candidate in top_candidates:
        prompt = f"""Based on this candidate's evaluation, give a final hiring recommendation.

    Candidate: {candidate['candidate_name']}
    Match score: {candidate['match_score']}/100
    Matched must-have skills: {candidate['matched_skills']}
    Required skills: {requirements.get('must_have_skills', [])}
    Detailed report: {candidate['detailed_report']}

    Respond with a JSON object in exactly this structure:
    {{
    "recommendation": "hire" or "no-hire" or "hire with reservations",
    "confidence": "high" or "medium" or "low",
    "justification": "1-2 sentence reason"
    }}

    Return ONLY the JSON."""

        response = call_llm(prompt)

        # NOTE: fixed a pre-existing bug — the retry call was unindented, so it
        # ran unconditionally on every candidate instead of only on a bad response.
        if not response or len(response.strip()) < 15 or "safety" in response.lower()[:20]:
            print(f"[final_recommendation] Suspicious response for {candidate['candidate_name']}, retrying: {response!r}")
            response = call_llm(prompt)

        try:
            verdict = json.loads(strip_json_fence(response))
        except json.JSONDecodeError:
            print(f"[final_recommendation] Failed to parse for {candidate['candidate_name']}: {response}")
            verdict = {"recommendation": "unknown", "confidence": "low", "justification": "Could not generate recommendation"}

        candidate["final_verdict"] = verdict
        print(f"[final_recommendation] {candidate['candidate_name']}: {verdict.get('recommendation')} ({verdict.get('confidence')})")

    return {"candidate_shortlist": shortlist}

def route_after_feedback(state: AgentState) -> str:
    return state["next_action"]

graph = StateGraph(AgentState)

graph.add_node("parse_jd", parse_jd)
graph.add_node("extract_requirements", extract_requirements)
graph.add_node("search_resumes", search_resumes)
graph.add_node("load_history", load_history)
graph.add_node("generate_report", generate_report)
graph.add_node("human_feedback", human_feedback)
graph.add_node("compare", compare_candidates)
graph.add_node("interview_questions", generate_interview_questions)
graph.add_node("explain", explain_ranking)
graph.add_node("final_recommendation", final_recommendation)
graph.add_node("save_results", save_results)
graph.add_edge(START, "parse_jd")
graph.add_edge("parse_jd", "extract_requirements")
graph.add_edge("extract_requirements", "search_resumes")
graph.add_edge("search_resumes", "load_history")
graph.add_edge("load_history", "generate_report")
graph.add_edge("generate_report", "final_recommendation")
graph.add_edge("final_recommendation", "save_results")
graph.add_edge("save_results", "human_feedback")

graph.add_conditional_edges(
    "human_feedback",
    route_after_feedback,
    {
        "refine_requirements": "extract_requirements",
        "research": "search_resumes",
        "compare": "compare",
        "interview_questions": "interview_questions",
        "explain": "explain",
        "end": END
    }
)

graph.add_edge("compare", "human_feedback")
graph.add_edge("interview_questions", "human_feedback")
graph.add_edge("explain", "human_feedback")

app = graph.compile()

async def run_agent(job_description: str) -> dict:
    """Connect to both MCP servers and run the graph until the user is done.
    job_description is a file name inside the resumes folder, or the JD text itself."""
    initial_state = {
        "conversation_history": [],
        "job_description": "",
        "requirements": {},
        "candidate_shortlist": [],
        "last_user_message": job_description,
        "next_action": ""
    }

    # Raised only after the sessions close; inside, it would arrive wrapped in exception groups.
    error = None
    async with (mcp_client.session("filesystem") as filesystem,
                mcp_client.session("candidate_db") as candidate_db):
        sessions.update(filesystem=filesystem, candidate_db=candidate_db)
        try:
            await discover_servers()
            final_state = await app.ainvoke(initial_state, config={"recursion_limit": 200})
        except Exception as e:
            error = e
        finally:
            sessions.clear()
    if error:
        raise error
    return final_state


async def main():
    parser = argparse.ArgumentParser(description="Match resumes to a job description.")
    parser.add_argument("jd", nargs="?", default="jd_01.txt",
                        help="job description file in the resumes folder (default: jd_01.txt)")
    args = parser.parse_args()
    _, model = chat_client()  # stops here with a clear message if there is no API key
    print(f"[llm] Using {model}")

    try:
        final_state = await run_agent(args.jd)
    except MCPToolError as e:
        raise SystemExit(f"Stopped: {e}")

    print("\nTop 5 candidates with final recommendations:")
    for c in final_state["candidate_shortlist"][:5]:
        verdict = c.get("final_verdict", {})
        print(f"\n{c['candidate_name']} ({c['match_score']}/100)")
        print(f"Verdict: {verdict.get('recommendation')} (confidence: {verdict.get('confidence')})")
        print(f"Reason: {verdict.get('justification')}")

    print("\n--- Conversation ended ---")

if __name__ == "__main__":
    asyncio.run(main())
