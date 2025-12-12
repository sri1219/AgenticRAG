import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from agent_manager import build_agent
from rag_utils import build_pdf_retriever_tool, query_pdf_directly


load_dotenv()

st.set_page_config(
    page_title="Smart Source Agent",
    page_icon="🔍",
    layout="wide",
)


def _to_lc_history(history: List[Dict[str, Any]]) -> List[Any]:
    messages: List[Any] = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _detect_source(result: Dict[str, Any]) -> str:
    steps = result.get("intermediate_steps", [])
    if steps:
        tool_name = steps[-1][0].tool
    else:
        tool_name = result.get("tool", None)
    source_map = {
        "pdf_knowledge_base": "Uploaded PDF",
        "tavily_search_results_json": "Tavily Web Search",
        "wikipedia": "Wikipedia",
        "arxiv": "Arxiv",
    }
    return source_map.get(tool_name, "Model (no tool used)")


def _render_chat():
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("source"):
                st.caption(f"Source: {msg['source']}")


def _ensure_agent(
    openrouter_key: str,
    api_base: Optional[str],
    tavily_key: Optional[str],
    pdf_tool: Optional[object],
) -> None:
    signature = (openrouter_key, api_base, tavily_key, id(pdf_tool))
    if st.session_state.get("agent_signature") == signature:
        return
    agent, tools = build_agent(
        openrouter_api_key=openrouter_key,
        openrouter_api_base=api_base,
        tavily_api_key=tavily_key,
        pdf_tool=pdf_tool,
    )
    st.session_state["agent_executor"] = agent
    st.session_state["tools"] = tools
    st.session_state["agent_signature"] = signature


def _process_pdf(uploaded_file, api_key: Optional[str], base_url: Optional[str]) -> Tuple[Optional[object], Optional[object]]:
    """Returns (pdf_tool, retriever)"""
    if uploaded_file is None:
        st.session_state["pdf_tool"] = None
        st.session_state["pdf_retriever"] = None
        st.session_state["pdf_name"] = None
        return None, None

    if (
        st.session_state.get("pdf_name") == uploaded_file.name
        and st.session_state.get("pdf_tool") is not None
    ):
        return st.session_state["pdf_tool"], st.session_state.get("pdf_retriever")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    pdf_tool, retriever = build_pdf_retriever_tool(tmp_path, api_key=api_key, base_url=base_url)
    st.session_state["pdf_tool"] = pdf_tool
    st.session_state["pdf_retriever"] = retriever
    st.session_state["pdf_name"] = uploaded_file.name
    return pdf_tool, retriever


def main() -> None:
    st.title("Agentic RAG with Tavily + GPT-4o + HuggingFace Embeddings")
    st.caption("Smart Source Agent: PDF-first, smart fallback to web, Wikipedia, or Arxiv.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "agent_executor" not in st.session_state:
        st.session_state["agent_executor"] = None

    with st.sidebar:
        st.subheader("API Keys")
        openrouter_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            value=os.getenv("OPENROUTER_API_KEY", ""),
            help="Stored in .env as OPENROUTER_API_KEY",
        )
        api_base = st.text_input(
            "OpenRouter Base URL",
            value=os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1"),
            help="Use https://openrouter.ai/api/v1 for OpenRouter",
        )
        tavily_key = st.text_input(
            "Tavily API Key",
            type="password",
            value=os.getenv("TAVILY_API_KEY", ""),
            help="Stored in .env as TAVILY_API_KEY",
        )

        st.subheader("Upload PDF")
        uploaded_file = st.file_uploader("Upload one PDF", type=["pdf"])
        st.markdown("Examples: 'Who is Einstein?' ➜ Wikipedia, 'Latest research on quantum computing' ➜ Arxiv")

    chosen_api_key = openrouter_key
    resolved_base = api_base
    if openrouter_key:
        resolved_base = "https://openrouter.ai/api/v1"
    pdf_tool, pdf_retriever = _process_pdf(
        uploaded_file,
        api_key=chosen_api_key,
        base_url=resolved_base if chosen_api_key else None,
    )

    if not chosen_api_key:
        st.warning("Please provide an OpenRouter API key to start chatting.")
        return

    _ensure_agent(openrouter_key, resolved_base, tavily_key, pdf_tool)
    agent_executor = st.session_state.get("agent_executor")

    _render_chat()

    prompt = st.chat_input("Ask a question about your PDF or the world...")
    if prompt and agent_executor:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = _to_lc_history(st.session_state["chat_history"])
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                output = ""
                source = ""
                
                # Step 1: Try direct PDF query first if PDF is available
                if pdf_retriever and pdf_tool:
                    try:
                        pdf_answer, found_info = query_pdf_directly(
                            pdf_retriever,
                            prompt,
                            api_key=chosen_api_key,
                            base_url=resolved_base,
                        )
                        if found_info:
                            # Found relevant info in PDF, use it
                            output = pdf_answer
                            source = "Uploaded PDF"
                        else:
                            # No relevant info in PDF, fall through to agent
                            st.info("No relevant information found in PDF. Searching external sources...")
                    except Exception as pdf_exc:  # noqa: BLE001
                        # If PDF query fails, fall through to agent
                        st.warning(f"PDF query failed: {pdf_exc}. Trying agent...")
                
                # Step 2: Use agent if no PDF or PDF didn't have answer
                if not output:
                    try:
                        result = agent_executor.invoke({"input": prompt, "chat_history": history})
                        output = result.get("output", "")
                        source = _detect_source(result)
                    except ValueError as exc:
                        error_msg = str(exc)
                        if "max iterations" in error_msg.lower() or "stopped due to" in error_msg.lower():
                            output = (
                                "⚠️ The agent took too many steps to answer your question.\n\n"
                                "**Possible reasons:**\n"
                                "- The information might not be available in the sources\n"
                                "- The question might be too complex or ambiguous\n"
                                "- The agent might be trying multiple tools unnecessarily\n\n"
                                "**Suggestions:**\n"
                                "- Try rephrasing your question to be more specific\n"
                                "- Check if the information exists in your PDF (if uploaded)\n"
                                "- Break down complex questions into simpler ones"
                            )
                            source = "Error (Max Iterations)"
                        else:
                            output = f"Sorry, I ran into an error: {exc}"
                            source = "Error"
                    except Exception as exc:  # noqa: BLE001
                        output = f"Sorry, I ran into an error: {exc}"
                        source = "Error"
                
                st.markdown(output)
                st.caption(f"Source: {source}")

        st.session_state["chat_history"].append(
            {"role": "assistant", "content": output, "source": source}
        )


if __name__ == "__main__":
    main()

