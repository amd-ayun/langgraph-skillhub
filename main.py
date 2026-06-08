'''
Description:
A simple command-line agent that integrates with SkillHub to load and use specialized skills on demand.
Setup: 
1. Set up uv -- run `uv init` and `uv sync` to create a new environment and install dependencies.
2. Run SkillHub locally or update SKILLHUB_REGISTRY in .env to point to a running instance.
Usage: 
Set environment variables in a .env file or your shell, then run `uv run main.py` and type requests.
'''

import json
import os
import urllib.error
import urllib.request
from typing import TypedDict

from dotenv import load_dotenv
from ddgs import DDGS
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv() # Load environment variables from .env file if present

LLM_GATEWAY_KEY = os.environ["LLM_GATEWAY_KEY"]
SKILLHUB_REGISTRY = os.environ.get("SKILLHUB_REGISTRY", "http://localhost:8080")
SKILLHUB_MOCK_USER = os.environ.get("SKILLHUB_MOCK_USER", "local-admin")


class Skill(TypedDict):
    name: str
    namespace: str
    slug: str
    description: str
    content: str  # lazy-loaded from SKILL.md


SKILLS: list[Skill] = [] # global variable to store the list of skills fetched from SkillHub at startup


def _skillhub_request(method: str, path: str) -> dict:
    """
    Make an authenticated request to the SkillHub API and return the JSON response.
    Raises RuntimeError if the request fails or returns a non-200 status code.
    """
    url = f"{SKILLHUB_REGISTRY}{path}"
    headers = {
        "Content-Type": "application/json",
        "X-Mock-User-Id": SKILLHUB_MOCK_USER,
    }
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"SkillHub API error {e.code}: {e.read().decode()}") from e


def _skillhub_request_raw(method: str, path: str) -> str:
    """
    Make an authenticated request to the SkillHub API and return the raw text response. 
    (Used to retrieve full content of SKILL.md files which may not be JSON.)
    Raises RuntimeError if the request fails or returns a non-200 status code.
    """
    url = f"{SKILLHUB_REGISTRY}{path}"
    headers = {"X-Mock-User-Id": SKILLHUB_MOCK_USER}
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"SkillHub API error {e.code}: {e.read().decode()}") from e


def _fetch_skills() -> list[Skill]:
    """
    Fetch the list of skills available to the current user from the SkillHub API.
    Returns a list of Skill dictionaries. (Not including the content of SKILL.md, which is loaded on demand.)
    Raises RuntimeError if the request fails.
    """
    resp = _skillhub_request("GET", "/api/v1/me/skills")
    skills = []
    for item in resp.get("data", {}).get("items", []):
        skills.append(Skill(
            name=item["slug"],
            namespace=item["namespace"],
            slug=item["slug"],
            description=item.get("description") or "",
            content="",
        ))
    return skills


def _build_system_prompt(skills: list[Skill]) -> SystemMessage:
    """
    Build the system prompt for the agent, including the list of available skills and instructions on how to use them.
    If no skills are available, returns a simple prompt without skill instructions.
    """
    if not skills:
        return SystemMessage("You are a helpful assistant.")

    skill_lines = "\n".join(
        f"- {s['name']}: {s['description']}" for s in skills
    )
    return SystemMessage(
        "You are a helpful assistant with access to specialized skills.\n\n"
        "Available skills (call load_skill with the skill name to activate one):\n"
        f"{skill_lines}\n\n"
        "When the user's request matches an available skill, call load_skill first "
        "to get the full instructions before responding."
    )


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for up-to-date information.

    Use this to look up current stock prices, news, analyst ratings, or any
    information that may have changed since the model's training cutoff.

    Args:
        query: The search query string.
        max_results: Number of results to return (default 5, max 10).
    """
    max_results = min(max_results, 10)
    results = DDGS().text(query, max_results=max_results)
    if not results:
        return "No results found."
    return "\n\n".join(
        f"**{r['title']}**\n{r['href']}\n{r['body']}" for r in results
    )


@tool
def load_skill(skill_name: str) -> str:
    """Load the full instructions for a specialized skill by name.

    Call this when the user's request matches one of the available skills listed
    in the system prompt. Returns the skill's full prompt and instructions.

    Args:
        skill_name: The name of the skill to load (e.g. 'write_sql').
    """
    skill = next((s for s in SKILLS if s["name"] == skill_name), None)
    if skill is None:
        available = ", ".join(s["name"] for s in SKILLS)
        return f"Unknown skill '{skill_name}'. Available skills: {available}"

    if skill["content"]:
        return skill["content"]

    try:
        path = f"/api/v1/skills/{skill['namespace']}/{skill['slug']}/tags/latest/file?path=SKILL.md"
        content = _skillhub_request_raw("GET", path)
    except RuntimeError as e:
        return f"Failed to load skill '{skill_name}': {e}"

    skill["content"] = content
    return content


def main() -> None:
    global SKILLS

    print("Fetching skills from SkillHub...")
    try:
        SKILLS = _fetch_skills()
        print(f"Loaded {len(SKILLS)} skill(s): {', '.join(s['name'] for s in SKILLS) or 'none'}")
    except RuntimeError as e:
        print(f"Warning: could not reach SkillHub ({e}). Continuing without skills.")
        SKILLS = []

    system_prompt = _build_system_prompt(SKILLS)

    # Can replace with AzureChatOpenAI or any other LLM that langchain supports by implementing a simple wrapper to match the expected interface
    llm = AzureChatOpenAI(
        azure_endpoint="https://llm-api.amd.com",
        azure_deployment="dvue-aoai-001-gpt4turbo",
        api_version="2024-02-01",
        api_key="dummy",
        temperature=0,
        max_tokens=3000,
        default_headers={"Ocp-Apim-Subscription-Key": LLM_GATEWAY_KEY},
    )
    agent = create_agent(
        llm,
        tools=[load_skill, web_search],
        system_prompt=system_prompt,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "main"}}

    print("Agent ready. Type your request (or 'exit' to quit).\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break

        response = agent.invoke({"messages": [{"role": "user", "content": user_input}]}, config)
        last_message = response["messages"][-1]
        print(f"Agent: {last_message.content}\n")


if __name__ == "__main__":
    main()
