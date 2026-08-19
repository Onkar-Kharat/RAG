# 📄 PDF RAG Chat

A Streamlit application for **Retrieval-Augmented Generation (RAG)** over PDF documents. Upload a PDF, build a searchable vector index, and ask questions in natural language — answered by the LLM provider of your choice, grounded in the document's actual content.

🔗 **Live Demo:** [onkarkharat-rag.streamlit.app](https://onkarkharat-rag.streamlit.app/)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/🦜%20LangChain-Framework-1C3C3C?style=for-the-badge" alt="LangChain" />
  <img src="https://img.shields.io/badge/🤗%20HuggingFace-Embeddings-FFD21E?style=for-the-badge" alt="HuggingFace" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Store-4B0082?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Store-0467DF?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS" />
</p>

<p align="left">
  <img src="https://img.shields.io/badge/OpenAI-API-412991?style=flat-square&logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/Groq-API-F55036?style=flat-square" alt="Groq" />
  <img src="https://img.shields.io/badge/Google%20Gemini-API-4285F4?style=flat-square&logo=google&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=flat-square" alt="Ollama" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License" />
</p>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Getting Better Answers](#getting-better-answers)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

This application implements a full **PDF → Chunk → Embed → Retrieve → Generate** pipeline behind a Streamlit UI:

```
 PDF Upload
     │
     ▼
 Text Extraction (PyPDFLoader)
     │
     ▼
 Chunking (Recursive or Semantic)
     │
     ▼
 Embedding (local, free — HuggingFace Sentence Transformers)
     │
     ▼
 Vector Store (ChromaDB or FAISS) ── cached to disk by content hash
     │
     ▼
 Retrieval (similarity or MMR search, auto-widening on thin results)
     │
     ▼
 LLM Generation (OpenAI / Groq / Gemini / Ollama)
     │
     ▼
 Answer + cited source chunks, shown in a chat interface
```

Embeddings are computed **locally and for free** using Sentence Transformers, so only the final answer-generation step requires (optionally) a paid API — or none at all if you run everything through a local Ollama model.

---

## Tech Stack

<table>
  <tr>
    <td align="center" width="110">
      <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="40" alt="Python"/><br/>
      <sub><b>Python</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://streamlit.io/images/brand/streamlit-mark-color.png" width="40" alt="Streamlit"/><br/>
      <sub><b>Streamlit</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://raw.githubusercontent.com/langchain-ai/langchain/master/docs/static/img/favicon.ico" width="40" alt="LangChain"/><br/>
      <sub><b>LangChain</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" width="40" alt="HuggingFace"/><br/>
      <sub><b>HuggingFace</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://avatars.githubusercontent.com/u/126733545?s=200&v=4" width="40" alt="ChromaDB"/><br/>
      <sub><b>ChromaDB</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://raw.githubusercontent.com/facebookresearch/faiss/main/faiss_logo.png" width="40" alt="FAISS"/><br/>
      <sub><b>FAISS</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://static.vecteezy.com/system/resources/previews/022/227/364/non_2x/openai-logo-icon-free-png.png" width="40" alt="OpenAI"/><br/>
      <sub><b>OpenAI</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://console.groq.com/favicon.ico" width="40" alt="Groq"/><br/>
      <sub><b>Groq</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://www.gstatic.com/lamda/images/gemini_sparkle_v002_dark4_e21b2e938d.svg" width="40" alt="Gemini"/><br/>
      <sub><b>Gemini</b></sub>
    </td>
    <td align="center" width="110">
      <img src="https://ollama.com/public/ollama.png" width="40" alt="Ollama"/><br/>
      <sub><b>Ollama</b></sub>
    </td>
  </tr>
</table>

> **Note:** Some logos are pulled from third-party CDNs and may not render in offline or restricted environments (e.g. private GitHub Enterprise instances without internet access). The Shields.io badges above are more reliable and will render everywhere GitHub does.

---

## Features

| Category | Details |
|---|---|
| **Document ingestion** | Upload any PDF directly through the browser |
| **Vector stores** | Choose between **ChromaDB** or **FAISS** |
| **Chunking strategies** | Fast recursive character splitting (configurable size/overlap) or semantic splitting based on embedding similarity |
| **Embeddings** | Local, free HuggingFace models (default: `all-MiniLM-L6-v2`), swappable |
| **LLM providers** | **OpenAI**, **Groq**, **Google Gemini**, or a fully local **Ollama** model — no vendor lock-in |
| **Retrieval controls** | Similarity or MMR search, adjustable `k`, automatic retry with a wider `k` when initial results are thin |
| **Answer quality controls** | "Detailed, simple English" vs. "Concise" answer style, adjustable temperature |
| **Transparency** | Optional debug panel showing exactly which chunks were retrieved before the answer is generated, plus a "Sources" expander on every response |
| **Smart caching** | Vector indexes are cached to disk, keyed by a hash of the PDF content and the chosen settings — re-uploading the same PDF with the same configuration loads instantly instead of re-embedding |
| **Chat interface** | Multi-turn conversation history within a session |

---

## Prerequisites

- Python 3.10+
- pip
- (Optional) API key for OpenAI, Groq, and/or Google Gemini
- (Optional) [Ollama](https://ollama.com) installed locally if you want to run models with no API key and no external calls

---

## Installation

1. **Clone or download** this project, then move into its directory.

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   You only need the SDK for the provider(s) you intend to use:

   | Provider | Package |
   |---|---|
   | OpenAI | `langchain-openai` |
   | Groq | `langchain-groq` |
   | Gemini | `langchain-google-genai` |
   | Ollama | `langchain-ollama` |

   All four are listed in `requirements.txt`; feel free to remove ones you won't use.

3. **(Optional) Set up Ollama** if you want a fully local, no-API-key option:

   ```bash
   # Install from https://ollama.com, then:
   ollama serve
   ollama pull llama3.2
   ```

4. **(Optional) Configure your `.env` file** so API keys are loaded automatically instead of pasted into the sidebar each session:

   ```bash
   cp .env.example .env
   ```

   Then open `.env` and fill in the keys for the provider(s) you plan to use:

   ```dotenv
   OPENAI_API_KEY=sk-...
   GROQ_API_KEY=gsk_...
   GOOGLE_API_KEY=AIza...
   OLLAMA_BASE_URL=http://localhost:11434
   ```

   The app reads `.env` automatically at startup via `python-dotenv`. Leave any variable blank to enter that key manually in the UI instead. **Never commit your real `.env` file** — it's already excluded via `.gitignore`.

---

## Configuration

Most configuration happens through the sidebar at runtime. API keys can either be **pre-loaded from `.env`** (recommended for local development) or **pasted directly into the sidebar** for a one-off session — a sidebar caption confirms when a key was picked up from `.env`.

| Setting | Description |
|---|---|
| **PDF Upload** | The source document to index |
| **Vector database** | `Chroma` or `FAISS` |
| **Chunking strategy** | `Recursive` (fast, default) or `Semantic` (slower, context-aware) |
| **Chunk size / overlap** | Tunable when using Recursive chunking (default: 1200 / 250 characters) |
| **Embedding model** | Any HuggingFace Sentence Transformers model name |
| **LLM provider & model** | OpenAI, Groq, Gemini, or Ollama, with provider-specific model options |
| **API key** | Required for OpenAI, Groq, and Gemini — auto-filled from `.env` if present, editable in the sidebar; not needed for Ollama |
| **Temperature** | Controls response creativity/determinism (0.0–1.0) |
| **Search type** | `similarity` or `mmr` (Maximal Marginal Relevance) |
| **k (chunks retrieved)** | How many chunks are passed to the LLM as context (1–20) |
| **Answer style** | `Detailed, simple English` or `Concise` |
| **Debug mode** | Show retrieved chunks before the answer is generated |

---

## Usage

> 💡 Want to try it without installing anything? Use the live demo: **[onkarkharat-rag.streamlit.app](https://onkarkharat-rag.streamlit.app/)**

1. **Start the app:**

   ```bash
   streamlit run app.py
   ```

2. **Upload a PDF** using the sidebar file picker.

3. **Choose your vector store and chunking strategy.**

4. **Select an LLM provider and model**, and supply an API key (skip this step for Ollama — just confirm `ollama serve` is running).

5. Click **Build / Load Index**. If this exact PDF + configuration was indexed before, it loads instantly from cache; otherwise it chunks and embeds the document.

6. **Ask questions** in the chat box. Each answer includes an expandable **Sources** panel showing the exact chunks used, and — if debug mode is enabled — the retrieved chunks are shown before the answer as well.

---

## Getting Better Answers

If the app responds with "I don't know" or similar despite the answer being in the PDF, try the following, roughly in order of impact:

1. **Raise `k`** in the sidebar (try 10–15) — the correct chunk may not have made the initial cut.
2. **Switch search type to `mmr`** — better for broad or "explain this concept" style questions.
3. **Enable debug mode** and inspect the retrieved chunks — confirm whether the relevant content was actually retrieved.
4. **Increase chunk size / overlap** if answers seem to be missing surrounding context.
5. **Switch to Semantic chunking** for documents with irregular structure or dense technical content.
6. **Lower temperature** slightly if answers seem inconsistent between runs.

---

## Project Structure

```
.
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env.example          # Template for API keys — copy to .env
├── .env                   # Your real API keys (gitignored, not committed)
├── .gitignore              # Excludes .env, caches, and rag_data/
├── README.md              # This file
└── rag_data/             # Auto-created at runtime
    ├── uploads/          # Cached copies of uploaded PDFs
    └── stores/            # Persisted vector indexes (Chroma / FAISS)
        ├── chroma/
        └── faiss/
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "Please enter an API key" | No key entered for a provider that requires one, and none found in `.env` | Add the key to `.env`, or enter it directly in the sidebar |
| Sidebar key field is empty despite `.env` being filled in | `.env` file wasn't copied from `.env.example`, or app wasn't restarted after editing it | Confirm `.env` exists in the project root and restart `streamlit run app.py` |
| Ollama requests fail | `ollama serve` not running, or model not pulled | Run `ollama serve` and `ollama pull <model>` |
| Slow indexing on large PDFs | Semantic chunking is compute-intensive | Switch to Recursive chunking for faster builds |
| Repeated "I don't know" answers | Retrieval isn't surfacing the right chunks | See [Getting Better Answers](#getting-better-answers) |
| Stale answers after editing the PDF | Cached index still matches an old hash | Check **Force rebuild** in the sidebar |

---

## Roadmap

- [x] Support for `.env` / environment-variable API keys for deployment without manual key entry
- [ ] Support for `st.secrets` as an alternative to `.env` for Streamlit Cloud deployments
- [ ] Multi-document indexing and cross-document Q&A
- [ ] Streaming token-by-token responses
- [ ] Export chat history and sources to Markdown/PDF
- [ ] Support for additional file types (DOCX, TXT, HTML)

---

## License

This project is provided as-is for internal, educational, or personal use. Add your preferred license (e.g., MIT) here before distributing.
