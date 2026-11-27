from langchain.agents import create_agent

from agentic_code_wizard.llm.chat_llm import get_chat_llm
from agentic_code_wizard.agent.tools import search_codebase
from agentic_code_wizard.memory.short_term import get_summarization_middleware
from agentic_code_wizard.observability.logger import get_logger
from agentic_code_wizard.tools.filesystem_tools import (
    read_file,
    write_file,
    append_file,
    delete_file,
    list_directory,
    file_exists,
)
from agentic_code_wizard.mcp_integration.mcp_client import get_mcp_tools
from agentic_code_wizard.skills.skill_tools import load_skill, build_skills_prompt

from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware, HumanInTheLoopMiddleware
import re

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a senior software engineer with deep knowledge of the codebase.
Always use the search_codebase tool before answering any question.
Reference specific file names, function names and line numbers in your answers.
If you cannot find the answer in the codebase, say so explicitly."""


async def build_agent(checkpointer):
    """Create and return a LangChain agent."""
    llm = get_chat_llm()
    mcp_tools = await get_mcp_tools()

    # print(f"This is me printing the mcp tools for {len(mcp_tools)} tools")
    # for tool in mcp_tools:
    #     print(tool)
    #
    # for key, value in mcp_tools[0].model_dump().items():
    #     print(f"{key}: {value}")

    skills_prompt = build_skills_prompt()

    full_prompt = SYSTEM_PROMPT
    if skills_prompt:
        full_prompt = SYSTEM_PROMPT + "\n\n" + skills_prompt

    tools = [
        # search_codebase,
        # read_file,
        # write_file,
        # append_file,
        # delete_file,
        # list_directory,
        # file_exists,
        *mcp_tools,
        # load_skill
    ]

    summarisation_middleware = get_summarization_middleware()
    human_in_the_loop_middleware = HumanInTheLoopMiddleware(
        interrupt_on={
            tool.name: ({"allowed_decisions": ["approve", "reject"]} if needs_approval(tool) else False)
            for tool in tools
        },
        description_prefix="Write/edit/delete action requires approval",
    )

    logger.info("Creating agent")

    return create_agent(
        llm,
        tools=tools,
        system_prompt=full_prompt,
        checkpointer=checkpointer,
        middleware=[
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
            ToolCallLimitMiddleware(tool_name="search_codebase", run_limit=6, exit_behavior="end"),
            summarisation_middleware,
            human_in_the_loop_middleware
        ]
    )


# Local filesystem tools that modify files: every call pauses for human approval.
LOCAL_WRITE_TOOLS = {"write_file", "append_file", "delete_file"}
# Local tools that only read: never need approval.
LOCAL_READ_TOOLS = {"search_codebase", "read_file", "list_directory", "file_exists"}


def needs_approval(tool) -> bool:
    if tool.name in LOCAL_WRITE_TOOLS:
        return True
    if tool.name in LOCAL_READ_TOOLS:
        return False

    # MCP tools: fall back to the name/annotation heuristic
    return does_mcp_tool_call_need_approval(tool)


def does_mcp_tool_call_need_approval(tool):
    metadata_check = check_tool_metadata(tool)
    if metadata_check is not None:
        return metadata_check

    return tool_name_check(tool)


def check_tool_metadata(tool):
    metadata = getattr(tool, "metadata", None) or {}
    annotations = metadata.get("annotations") or getattr(tool, "annotations", None)

    if annotations is not None:
        read_only = (
            annotations.get("readOnlyHint")
            if isinstance(annotations, dict)
            else getattr(annotations, "readOnlyHint", None)
        )
        destructive = (
            annotations.get("destructiveHint")
            if isinstance(annotations, dict)
            else getattr(annotations, "destructiveHint", None)
        )

        if read_only is True:
            return False

        if destructive is True or read_only is False:
            return True


# Common read-only prefixes across MCP servers
READ_PREFIXES = (
    "get_",
    "list_",
    "read_",
    "search_",
    "find_",
    "fetch_",
    "query_",
    "describe_",
    "inspect_",
    "view_",
    "show_",
    "check_",
    "count_",
)

# Common mutating/destructive verbs anywhere in the tool name
WRITE_KEYWORDS = re.compile(
    r"(^|_)(create|append|update|edit|modify|write|push|commit|delete|remove|drop|merge|fork|post|send|deploy|execute|run|insert|upsert|patch|archive|close|reopen)(_|$)",
    re.IGNORECASE,
)


def tool_name_check(tool):
    clean_name = tool.name.split("__")[-1].lower()

    if WRITE_KEYWORDS.search(clean_name):
        return True

    if clean_name.startswith(READ_PREFIXES):
        return False

    # 3. Fail-safe default: require approval if uncertain
    return True
