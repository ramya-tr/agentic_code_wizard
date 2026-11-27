from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from agentic_code_wizard.agent.factory import build_agent
from agentic_code_wizard.observability.logger import get_logger

logger = get_logger(__name__)


async def handle_query(agent, question: str, thread_id: str, ask_approval) -> str:
    """Entry point for all user queries - invokes the agent.

    `ask_approval(action) -> "approve" | "reject"` is called for every write/edit/delete
    tool call the agent wants to make. The agent is paused until each one is decided.
    """

    logger.info(f"Handling query for session {thread_id}: {question}")

    agent_config = {"configurable": {"thread_id": thread_id}}
    try:
        response = await agent.ainvoke({"messages": [{"role": "user", "content": question}]}, agent_config)

        while response.get("__interrupt__"):
            decisions = []
            for interrupt in response["__interrupt__"]:
                for action in interrupt.value["action_requests"]:
                    decisions.append({"type": ask_approval(action)})
            response = await agent.ainvoke(Command(resume={"decisions": decisions}), agent_config)

        return response["messages"][-1].content

    except Exception as e:
        logger.error(f"Agent error: {e}")
        return f"Error: {e}"
