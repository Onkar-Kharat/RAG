"""
Streamlit RAG App
------------------
Upload a PDF -> chunk it -> embed it (local, free HuggingFace embeddings) ->
store it in ChromaDB or FAISS -> ask questions answered by an LLM of your
choice (OpenAI / Groq / Gemini / Ollama - local).

Run with:
    streamlit run app.py
"""

import os
import hashlib
import shutil
from pathlib import Path
from dotenv import load_dotenv

import streamlit as st

# ------------------------------------------------------------------
# Load environment variables from .env (never commit real keys)
# ------------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")

DATA_DIR = Path("rag_data")
UPLOAD_DIR = DATA_DIR / "uploads"
STORE_DIR = DATA_DIR / "stores"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STORE_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL_DEFAULT = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

LLM_PROVIDERS = ["OpenAI", "Groq", "Gemini", "Ollama"]
PROVIDERS_NEEDING_KEY = {"OpenAI", "Groq", "Gemini"}  # Ollama runs locally, no key

# Placeholder text shown in the "Model" field per provider, just to hint at
# the expected format — the user types/pastes whatever model they want.
MODEL_PLACEHOLDER = {
    "OpenAI": "e.g. gpt-4o-mini",
    "Groq": "e.g. llama-3.3-70b-versatile",
    "Gemini": "e.g. gemini-2.0-flash",
    "Ollama": "e.g. llama3.2:latest",
}

# Maps each provider to the .env variable that can pre-fill its API key.
# Keys live only in .env (gitignored) — never hardcoded here.
PROVIDER_ENV_KEYS = {
    "OpenAI": "OPENAI_API_KEY",
    "Groq": "GROQ_API_KEY",
    "Gemini": "GOOGLE_API_KEY",
}
OLLAMA_BASE_URL_DEFAULT = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def bytes_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:16]


@st.cache_resource(show_spinner=False)
def get_embedding_model(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)


def split_documents(docs, strategy: str, embedding, chunk_size: int = 1200, chunk_overlap: int = 250):
    if strategy == "Semantic (slower, smarter)":
        from langchain_experimental.text_splitter import SemanticChunker

        splitter = SemanticChunker(
            embedding,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=90,
        )
        return splitter.split_documents(docs)
    else:  # Recursive character splitter (fast, default)
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        # Bigger chunks + generous overlap = each chunk carries more
        # surrounding context, so a fact isn't sliced away from the
        # sentence that explains it. This is the #1 fix for "I don't
        # know" answers when the info IS in the PDF.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(docs)


def build_or_load_vectorstore(
    pdf_bytes: bytes,
    pdf_name: str,
    vector_db: str,
    chunk_strategy: str,
    embed_model_name: str,
    force_rebuild: bool = False,
    chunk_size: int = 1200,
    chunk_overlap: int = 250,
):
    """Load an existing vector store from disk if the (file + config)
    combination was already indexed, otherwise build it from scratch."""
    from langchain_community.document_loaders import PyPDFLoader

    config_key = (
        f"{bytes_hash(pdf_bytes)}_{vector_db}_{chunk_strategy}_{embed_model_name}"
        f"_{chunk_size}_{chunk_overlap}"
    )
    config_key = hashlib.md5(config_key.encode()).hexdigest()[:16]
    persist_dir = STORE_DIR / vector_db.lower() / config_key
    hash_file = persist_dir / "source.hash"
    current_hash = bytes_hash(pdf_bytes)

    embedding = get_embedding_model(embed_model_name)

    already_built = (
        persist_dir.exists()
        and hash_file.exists()
        and hash_file.read_text().strip() == current_hash
        and not force_rebuild
    )

    if already_built:
        if vector_db == "Chroma":
            from langchain_chroma import Chroma

            vs = Chroma(persist_directory=str(persist_dir), embedding_function=embedding)
        else:
            from langchain_community.vectorstores import FAISS

            vs = FAISS.load_local(
                str(persist_dir), embedding, allow_dangerous_deserialization=True
            )
        try:
            n_existing = vs._collection.count() if vector_db == "Chroma" else vs.index.ntotal
        except Exception:
            n_existing = -1
        return vs, False, n_existing  # False = not freshly rebuilt

    # (Re)build ----------------------------------------------------
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded PDF to a temp file so PyPDFLoader can read it
    tmp_path = UPLOAD_DIR / f"{current_hash}_{pdf_name}"
    tmp_path.write_bytes(pdf_bytes)

    docs = PyPDFLoader(str(tmp_path)).load()
    chunks = split_documents(docs, chunk_strategy, embedding, chunk_size, chunk_overlap)

    if vector_db == "Chroma":
        from langchain_chroma import Chroma

        vs = Chroma.from_documents(
            documents=chunks, embedding=embedding, persist_directory=str(persist_dir)
        )
    else:
        from langchain_community.vectorstores import FAISS

        vs = FAISS.from_documents(chunks, embedding)
        vs.save_local(str(persist_dir))

    hash_file.write_text(current_hash)
    return vs, True, len(chunks)


def build_llm(
    provider: str,
    model_name: str,
    api_key: str,
    temperature: float,
    ollama_base_url: str = "http://localhost:11434",
):
    if not model_name:
        raise ValueError(f"Please enter a model name for {provider}.")
    if provider in PROVIDERS_NEEDING_KEY and not api_key:
        raise ValueError(f"Please enter an API key for {provider}.")

    if provider == "Ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model_name, base_url=ollama_base_url, temperature=temperature)

    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name, api_key=api_key, temperature=temperature)

    if provider == "Groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model_name, api_key=api_key, temperature=temperature)

    if provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name, google_api_key=api_key, temperature=temperature
        )

    raise ValueError(f"Unknown provider: {provider}")


def format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "sources"?}
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "index_label" not in st.session_state:
    st.session_state.index_label = None

# ------------------------------------------------------------------
# Sidebar — configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("1. Upload PDF")
    uploaded_pdf = st.file_uploader("Choose a PDF", type=["pdf"])

    st.subheader("2. Vector database")
    vector_db = st.radio("Store type", ["Chroma", "FAISS"], horizontal=True)

    chunk_strategy = st.selectbox(
        "Chunking strategy",
        ["Recursive (fast, default)", "Semantic (slower, smarter)"],
    )

    if chunk_strategy.startswith("Recursive"):
        col_a, col_b = st.columns(2)
        with col_a:
            chunk_size = st.number_input("Chunk size", 300, 4000, 1200, 100)
        with col_b:
            chunk_overlap = st.number_input("Chunk overlap", 0, 1000, 250, 50)
    else:
        chunk_size, chunk_overlap = 1200, 250  # unused by semantic splitter

    embed_model_name = st.text_input(
        "Embedding model (HuggingFace, local & free)", value=EMBED_MODEL_DEFAULT
    )

    st.subheader("3. LLM provider")
    provider = st.selectbox("Provider", LLM_PROVIDERS)
    model_name = st.text_input(
        "Model",
        placeholder=MODEL_PLACEHOLDER.get(provider, ""),
        help="Type or paste the exact model name/ID your provider expects.",
    )

    api_key = ""
    ollama_base_url = OLLAMA_BASE_URL_DEFAULT
    if provider in PROVIDERS_NEEDING_KEY:
        env_var = PROVIDER_ENV_KEYS[provider]
        env_key = os.getenv(env_var, "")
        api_key = st.text_input(
            f"{provider} API key",
            value=env_key,
            type="password",
            help=f"Pre-filled from {env_var} in your .env if set. "
            "Override here for a one-off session key — nothing typed here is saved to disk.",
        )
    else:  # Ollama — local, no key, just needs the server running
        ollama_base_url = st.text_input("Ollama base URL", value=ollama_base_url)
        st.caption("Make sure `ollama serve` is running and the model is pulled locally.")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)

    st.subheader("4. Retrieval")
    search_type = st.selectbox(
        "Search type",
        ["similarity", "mmr"],
        help="MMR pulls back more varied chunks instead of near-duplicates — "
        "often better for broad/explain-style questions.",
    )
    top_k = st.slider(
        "Chunks to retrieve (k)", 1, 20, 8,
        help="Higher k = more context handed to the LLM. If you're getting "
        "'I don't know' on things that ARE in the PDF, raise this first.",
    )
    answer_style = st.radio(
        "Answer style",
        ["Detailed, simple English", "Concise"],
        index=0,
    )
    show_debug = st.checkbox("Show retrieved chunks before the answer (debug)", value=True)

    st.subheader("5. Build index")
    force_rebuild = st.checkbox("Force rebuild (ignore cached index)")
    build_clicked = st.button("🔨 Build / Load Index", use_container_width=True)

    if build_clicked:
        if not uploaded_pdf:
            st.error("Upload a PDF first.")
        else:
            with st.spinner("Processing PDF — chunking & embedding..."):
                try:
                    pdf_bytes = uploaded_pdf.getvalue()
                    vs, freshly_built, n_chunks = build_or_load_vectorstore(
                        pdf_bytes=pdf_bytes,
                        pdf_name=uploaded_pdf.name,
                        vector_db=vector_db,
                        chunk_strategy=chunk_strategy,
                        embed_model_name=embed_model_name,
                        force_rebuild=force_rebuild,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    st.session_state.vectorstore = vs
                    st.session_state.index_label = (
                        f"{uploaded_pdf.name} · {vector_db} · {chunk_strategy.split(' ')[0]} "
                        f"· {n_chunks} chunks"
                    )
                    st.session_state.messages = []
                    if freshly_built:
                        st.success("Index built and cached ✅")
                    else:
                        st.success("Loaded existing cached index ⚡ (instant)")
                except Exception as e:
                    st.error(f"Failed to build index: {e}")

    if st.session_state.index_label:
        st.info(f"Active index:\n**{st.session_state.index_label}**")

    st.divider()
    with st.expander("ℹ️ API key help"):
        st.markdown(
            "- **OpenAI**: platform.openai.com/api-keys\n"
            "- **Groq**: console.groq.com/keys\n"
            "- **Gemini**: aistudio.google.com/apikey\n\n"
            "Add keys to a local `.env` file (see `.env.example`) so they "
            "pre-fill automatically, or paste one in above for a one-off "
            "session. Either way, keys are never written to disk by this "
            "app and never appear in the app's source code."
        )

# ------------------------------------------------------------------
# Main — chat interface
# ------------------------------------------------------------------
st.title("📄 PDF RAG Chat")
st.caption("Upload a PDF, build an index (Chroma or FAISS), then ask questions answered by OpenAI, Groq, Gemini, or a local Ollama model.")

if not st.session_state.vectorstore:
    st.warning("👈 Upload a PDF and click **Build / Load Index** in the sidebar to get started.")
else:
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for i, s in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i}** (page {s.metadata.get('page', '?')})")
                        st.text(s.page_content[:500])

    question = st.chat_input("Ask a question about your PDF...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                # ---- 1. Retrieve, with an automatic wider retry -------
                def retrieve(k, stype):
                    kwargs = {"k": k}
                    if stype == "mmr":
                        kwargs["fetch_k"] = max(k * 4, 20)
                        kwargs["lambda_mult"] = 0.5
                    retriever = st.session_state.vectorstore.as_retriever(
                        search_type=stype, search_kwargs=kwargs
                    )
                    return retriever.invoke(question)

                with st.spinner("Retrieving relevant chunks..."):
                    relevant = retrieve(top_k, search_type)
                    widened = False
                    if len(relevant) < top_k and top_k < 20:
                        # Try to pull in more context automatically
                        wider = retrieve(min(top_k * 2, 20), search_type)
                        if len(wider) > len(relevant):
                            relevant = wider
                            widened = True

                if show_debug:
                    with st.expander(
                        f"🔍 Retrieved {len(relevant)} chunk(s)"
                        + (" (auto-widened search)" if widened else ""),
                        expanded=False,
                    ):
                        for i, s in enumerate(relevant, 1):
                            st.markdown(f"**Chunk {i}** — page {s.metadata.get('page', '?')}")
                            st.text(s.page_content[:600])

                if not relevant:
                    answer = (
                        "I couldn't find anything related to that in the PDF. "
                        "Try rephrasing the question, raising **k** in the sidebar, "
                        "or switching search type to **mmr**."
                    )
                    st.markdown(answer)
                else:
                    with st.spinner(f"Asking {provider} ({model_name})..."):
                        from langchain_core.prompts import ChatPromptTemplate

                        llm = build_llm(
                            provider, model_name, api_key, temperature, ollama_base_url
                        )

                        if answer_style == "Detailed, simple English":
                            style_instructions = (
                                "Write a THOROUGH, well-structured answer in simple, "
                                "easy-to-understand English (avoid jargon; if you must "
                                "use a technical term, briefly explain it in plain words "
                                "right after). Aim for several sentences or short "
                                "paragraphs, not a one-liner. Use bullet points or "
                                "numbered steps when that makes the explanation clearer. "
                                "Combine and synthesize information from ALL the context "
                                "chunks below — don't just quote one sentence."
                            )
                        else:
                            style_instructions = (
                                "Write a clear, direct answer in a few sentences."
                            )

                        system_prompt = (
                            "You are a helpful assistant answering questions about a "
                            "PDF document using the context chunks retrieved below.\n\n"
                            f"{style_instructions}\n\n"
                            "Ground your answer in the context — do not invent facts "
                            "that aren't supported by it. However, the context may "
                            "describe the answer using different wording than the "
                            "question; use your own understanding to connect the dots "
                            "and explain the concept, rather than requiring an exact "
                            "phrase match.\n\n"
                            "Only reply with something like 'The document doesn't "
                            "cover this' if the context truly contains nothing "
                            "related to the question at all — if it contains partial "
                            "or related information, explain what it does say instead "
                            "of refusing.\n\n"
                            "Context:\n{context}"
                        )

                        prompt = ChatPromptTemplate.from_messages(
                            [
                                ("system", system_prompt),
                                ("human", "{question}"),
                            ]
                        )
                        msg = prompt.format_messages(
                            context=format_docs(relevant), question=question
                        )
                        answer = llm.invoke(msg).content
                    st.markdown(answer)
                    with st.expander("Sources used for this answer"):
                        for i, s in enumerate(relevant, 1):
                            st.markdown(f"**Chunk {i}** (page {s.metadata.get('page', '?')})")
                            st.text(s.page_content[:500])

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": relevant}
                )
            except Exception as e:
                err = f"Error: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
