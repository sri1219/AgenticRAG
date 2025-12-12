"""Utilities for building a PDF retriever tool for the Smart Source Agent."""

import os
from typing import Optional, Tuple

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI


def build_pdf_retriever_tool(
    file_path: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[object, VectorStoreRetriever]:
    """
    Ingest a PDF and return a retriever tool plus the underlying retriever.

    The tool is named "pdf_knowledge_base" and is intended to be attached to
    the agent so it can search the uploaded PDF before using external tools.
    """
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = splitter.split_documents(documents)

    # Use OpenRouter default base if the key looks like OpenRouter and no base was provided.
    resolved_base = base_url
    using_openrouter = bool(api_key and api_key.startswith("sk-or-"))
    if using_openrouter:
        resolved_base = "https://openrouter.ai/api/v1"

    # OpenRouter expects provider prefixes for OpenAI models.
    model_name = "text-embedding-3-small"
    default_headers = None
    if using_openrouter:
        # OpenRouter requires provider prefix and referer/title headers.
        model_name = "openai/text-embedding-3-small"
        referer = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
        site_name = os.getenv("OPENROUTER_SITE_NAME", "Smart Source Agent")
        default_headers = {
            "HTTP-Referer": referer,
            "X-Title": site_name,
        }

    embeddings = OpenAIEmbeddings(
        model=model_name,
        api_key=api_key,
        base_url=resolved_base,
        default_headers=default_headers,
    )
    vectorstore = FAISS.from_documents(splits, embeddings)
    # Increase k to get more context, use MMR for diversity
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 8, "fetch_k": 20}  # Get more chunks for better context
    )

    tool = create_retriever_tool(
        retriever,
        name="pdf_knowledge_base",
        description=(
            "Search the user's uploaded PDF document for relevant information. "
            "Use this tool FIRST if the question might be answered by the uploaded document. "
            "After calling this tool, provide your answer immediately based on the results. "
            "Only call other tools if this search returns no relevant information."
        ),
    )
    return tool, retriever


def query_pdf_directly(
    retriever: VectorStoreRetriever,
    question: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Directly query the PDF using RAG and return answer.
    Returns: (answer, found_relevant_info)
    """
    # Retrieve relevant chunks
    docs = retriever.get_relevant_documents(question)
    
    if not docs or len(docs) == 0:
        return "No relevant information found in the PDF.", False
    
    # Check if any docs have meaningful content
    combined_text = "\n\n".join([doc.page_content for doc in docs])
    if len(combined_text.strip()) < 50:  # Too short to be meaningful
        return "No relevant information found in the PDF.", False
    
    # Use LLM to generate answer from context
    resolved_base = base_url
    using_openrouter = bool(api_key and api_key.startswith("sk-or-"))
    if using_openrouter:
        resolved_base = "https://openrouter.ai/api/v1"
    
    model_name = "gpt-4o-mini"
    default_headers = None
    if using_openrouter:
        model_name = f"openai/{model_name}"
        referer = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
        site_name = os.getenv("OPENROUTER_SITE_NAME", "Smart Source Agent")
        default_headers = {
            "HTTP-Referer": referer,
            "X-Title": site_name,
        }
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Answer the question based ONLY on the provided context from a PDF document. "
                   "If the context doesn't contain enough information to answer the question, say so clearly. "
                   "Be concise and accurate."),
        ("human", "Context from PDF:\n\n{context}\n\nQuestion: {question}\n\nAnswer:")
    ])
    
    llm = ChatOpenAI(
        model=model_name,
        temperature=0.0,
        api_key=api_key,
        base_url=resolved_base,
        default_headers=default_headers,
    )
    
    chain = prompt | llm
    answer = chain.invoke({"context": combined_text, "question": question})
    
    # Check if answer indicates no relevant info
    answer_text = answer.content if hasattr(answer, 'content') else str(answer)
    if any(phrase in answer_text.lower() for phrase in [
        "no relevant", "not found", "doesn't contain", "not in the", 
        "cannot answer", "unable to find"
    ]):
        return answer_text, False
    
    return answer_text, True

