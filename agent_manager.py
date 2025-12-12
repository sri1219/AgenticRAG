"""Agent manager for the Smart Source Agent."""

import os
from typing import Optional, Sequence, Tuple

from langchain.agents import create_tool_calling_agent
from langchain.agents.agent import AgentExecutor
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper


SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant. You have access to a PDF uploaded by the user. "
    "CRITICAL RULES:\n"
    "1. If a PDF tool (pdf_knowledge_base) is available, ALWAYS search it FIRST.\n"
    "2. After calling pdf_knowledge_base, IMMEDIATELY provide your answer based on the results. DO NOT call any other tools.\n"
    "3. Only if pdf_knowledge_base returns NO results or explicitly says 'no relevant information', "
    "then choose ONE external tool: Tavily (current events/web), Wikipedia (encyclopedic), or Arxiv (research papers).\n"
    "4. After calling ONE external tool, IMMEDIATELY provide your answer. DO NOT call additional tools.\n"
    "5. Your final answer should clearly state which source you used.\n"
    "Remember: Maximum 2 tool calls total (1 PDF + 1 external if needed, or just 1 external if no PDF)."
)


def _build_tools(pdf_tool: Optional[BaseTool], tavily_max_results: int) -> Sequence[BaseTool]:
    tools: list[BaseTool] = []
    if pdf_tool:
        tools.append(pdf_tool)

    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(lang="en"))
    arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
    tavily = TavilySearchResults(max_results=tavily_max_results)

    tools.extend([wiki, tavily, arxiv])
    return tools


def build_agent(
    openrouter_api_key: str,
    openrouter_api_base: str = "https://openrouter.ai/api/v1",
    tavily_api_key: Optional[str] = None,
    pdf_tool: Optional[BaseTool] = None,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    tavily_max_results: int = 5,
) -> Tuple[AgentExecutor, Sequence[BaseTool]]:
    """Create the agent executor and tool set (OpenRouter only)."""
    api_key = openrouter_api_key
    base_url = openrouter_api_base

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if tavily_api_key:
        os.environ["TAVILY_API_KEY"] = tavily_api_key

    tools = _build_tools(pdf_tool, tavily_max_results)

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=SYSTEM_INSTRUCTIONS),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    # Use OpenRouter-prefixed model id when targeting OpenRouter.
    model_name = model
    if base_url and "openrouter.ai" in base_url and not model.startswith("openai/"):
        model_name = f"openai/{model}"

    default_headers = None
    if base_url and "openrouter.ai" in base_url:
        referer = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
        site_name = os.getenv("OPENROUTER_SITE_NAME", "Smart Source Agent")
        default_headers = {
            "HTTP-Referer": referer,
            "X-Title": site_name,
        }

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers,
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        return_intermediate_steps=True,
        max_iterations=50,
        max_execution_time=None,
        handle_parsing_errors=True,
    )
    return executor, tools

