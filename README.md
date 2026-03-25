<div align="center">

# 🩺 Arogya Mitra — Your AI Health Companion

### *Bridging the gap between complex medical knowledge and everyday health decisions.*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-Webhook-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3-F55036?style=for-the-badge&logo=meta&logoColor=white)](https://groq.com/)
[![Supabase](https://img.shields.io/badge/Supabase-pgvector-3FCF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com/)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-Cloud_API-25D366?style=for-the-badge&logo=whatsapp&logoColor=white)](https://developers.facebook.com/docs/whatsapp/cloud-api)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

</div>

---

## 📖 Overview

High-quality medical guidance is often locked behind expensive consultations or buried in complex research papers. **Arogya Mitra** (meaning *"Health Friend"* in Hindi) bridges this gap by providing an AI-driven **"First Response"** health companion over WhatsApp.

Unlike generic chatbots that rely solely on LLM generation (which can hallucinate), Arogya Mitra uses a sophisticated **RAG (Retrieval-Augmented Generation)** pipeline to ensure every piece of health information is **retrieved from verified medical knowledge bases** and then synthesized by a powerful LLM — delivering accuracy you can trust.

> **Who is this for?**
> - 🧑‍🤝‍🧑 **Users:** Individuals seeking instant, reliable health tracking and medical information via a familiar interface (WhatsApp).
> - 👩‍💻 **Developers / Recruiters:** Those interested in the implementation of **Multi-Agent Systems**, **RAG Pipelines**, and **Local LLM deployment** (Ollama) for privacy-sensitive data like health records.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🩺 **Smart Triage & Emergency Detection** | An AI classifier with ESI-level scoring instantly identifies life-threatening emergencies and routes them to an immediate response pathway. |
| 📚 **RAG-Powered Medical Q&A** | Answers are grounded in verified clinical guidelines stored in a pgvector database — not just generated from thin air. |
| 💊 **Medication Reminders & Adherence Logging** | Set daily pill reminders via natural language. Log "Taken" or "Missed" to build a personal adherence history. |
| 🗣️ **Voice Note Understanding** | Send a voice message on WhatsApp — Arogya Mitra transcribes it via **Whisper** and responds intelligently. |
| 📍 **Nearest Hospital Finder** | Drop a GPS location pin and instantly receive the 3 closest hospitals/clinics with Google Maps links, powered by OpenStreetMap. |
| 🌍 **Multilingual Support** | Automatic language detection allows users to communicate in Hindi, Tamil, Telugu, and other Indian languages. |
| 🧠 **Persistent Patient Memory** | Remembers your name, age, conditions, and medications across sessions via Supabase, personalizing every interaction. |
| 🔒 **Privacy-First Local Mode** | Switch to `ideal` mode to run inference entirely on your machine using **Ollama** — zero data leaves your network. |

---

## 🏗️ System Architecture

Arogya Mitra is built as a **multi-agent orchestration system** using **LangGraph**, where specialized AI agents collaborate to handle different types of medical queries. The system is designed around three core pillars:

![Arogya Mitra Architecture](link-to-architecture-diagram)

### 🧩 Pillar 1: Multi-Agent Orchestration (LangGraph)

Instead of a single monolithic prompt, the system deploys **7 specialized nodes** orchestrated by a central **Triage Classifier (Agent 1)** that acts as the intelligent router:

```
                          ┌─────────────────────────────┐
                          │       START (Webhook)       │
                          └─────────────┬───────────────┘
                                        │
                          ┌─────────────▼────────────────┐
                     ┌────│     Triage Classifier        │────┐
                     │    │   (Agent 1 — Llama 3.1-8B)   │    │
                     │    └──────┬──────┬──────┬─────────┘    │
                     │           │      │      │              │
              ┌──────▼───┐  ┌────▼───┐  │  ┌───▼────┐  ┌──────▼──────┐
              │EMERGENCY │  │ TRIAGE │  │  │REMINDER│  │ ONBOARDING  │
              │ Response │  │Reasoner│  │  │ Agent  │  │  (Welcome)  │
              │(Hardcoded)│ │(70B)   │  │  │(Agent3)│  │             │
              └──────┬───┘  └───┬────┘  │  └───┬────┘  └────────┬────┘
                     │          │       │      │                │
                     │          │  ┌────▼────────── ──┐         │
                     │          │  │  GENERAL Path    │         │
                     │          │  │  (Fan-Out)       │         │
                     │          │  │                  │         │
                     │          │  │ ┌──────────────┐ │         │
                     │          │  │ │Profile       │ │         │
                     │          │  │ │Extractor     │ │         │
                     │          │  │ └──────┬───────┘ │         │
                     │          │  │ ┌──────────────┐ │         │
                     │          │  │ │Clinical RAG  │ │         │
                     │          │  │ │Retriever     │ │         │
                     │          │  │ └──────┬───────┘ │         │
                     │          │  │        │         │         │
                     │          │  │ ┌──────▼───────┐ │         │
                     │          │  │ │  Response    │ │         │
                     │          │  │ │  Generator   │ │         │
                     │          │  │ │  (70B LLM)   │ │         │
                     │          │  │ └──────┬───────┘ │         │
                     │          │  └────────┼─────────┘         │
                     │          │           │                   │
                     └──────────┴───────────┼───────────────────┘
                                            │
                              ┌─────────────▼───────────────┐
                              │      Memory Manager         │
                              │  (Context Window Cleanup)   │
                              └─────────────┬───────────────┘
                                            │
                                           END
```

### 📚 Pillar 2: Hierarchical Semantic Chunking (RAG)

The RAG pipeline doesn't just naively split text. It uses **Docling** — an advanced document understanding engine — to semantically parse complex medical PDFs, preserving table structures and paragraph context. The chunks are then:

1. **Parsed** with layout-aware extraction (`ingestion/doc_parser.py`)
2. **Split** using `RecursiveCharacterTextSplitter` with optimized overlap (`ingestion/chunking.py`)
3. **Embedded** using `BAAI/bge-small-en-v1.5` (a HuggingFace model optimized for semantic search)
4. **Stored** in **Supabase pgvector** for lightning-fast similarity retrieval

This ensures the LLM receives contextually rich, medically relevant chunks — not random fragments of text.

### 🔒 Pillar 3: Privacy-First Design (Dual-Stack Architecture)

Arogya Mitra supports two runtime modes, controlled by a single environment variable (`ACTIVE_MODE`):

| Mode | LLM Provider | Best For |
|---|---|---|
| `practical` | **Groq Cloud** (Llama 3.1-8B + Llama 3.3-70B) | Fast deployment, low-cost cloud inference |
| `ideal` | **Ollama Local** (Llama3 8B + Med42-v2) | Full privacy — zero data leaves your machine |

By switching to `ideal` mode with Ollama, sensitive health queries are processed **entirely on-premise**, making it suitable for environments with strict data residency requirements.

![Local Inference Logs](link-to-terminal-gif)

---

## 🚀 Getting Started

### Prerequisites

Ensure you have the following installed:

- **Python 3.11+**
- **Git**
- **Docker** (for containerized deployment)
- **Ollama** (optional, only for `ideal` / local mode — [Install Ollama](https://ollama.com/download))

You will also need accounts for the following cloud services (for `practical` mode):

| Service | Purpose | Link |
|---|---|---|
| Groq | LLM Inference (Llama 3.x) | [console.groq.com](https://console.groq.com/) |
| Supabase | PostgreSQL + pgvector DB | [supabase.com](https://supabase.com/) |
| Upstash | Managed Redis Queue | [upstash.com](https://upstash.com/) |
| Meta for Developers | WhatsApp Cloud API | [developers.facebook.com](https://developers.facebook.com/) |

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/githarshking/Medical-chatBot.git
cd Medical-chatBot

# 2. Create and activate a virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root with the following variables:

```env
# ──────────────────────────────────────────────
# 🔑 CORE CONFIGURATION
# ──────────────────────────────────────────────
# Toggle between 'practical' (Groq Cloud) or 'ideal' (Local Ollama)
ACTIVE_MODE=practical

# ──────────────────────────────────────────────
# ☁️ PRACTICAL STACK (Cloud Services)
# ──────────────────────────────────────────────
GROQ_API_KEY=your_groq_api_key

# ──────────────────────────────────────────────
# 🗄️ SUPABASE (Database + Vector Store)
# ──────────────────────────────────────────────
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your_supabase_service_role_key
SUPABASE_DB_URI=postgresql://postgres:password@db.your-project.supabase.co:5432/postgres

# ──────────────────────────────────────────────
# 📨 REDIS MESSAGE QUEUE (Upstash)
# ──────────────────────────────────────────────
UPSTASH_REDIS_URL=rediss://default:your_token@your-instance.upstash.io:6379

# ──────────────────────────────────────────────
# 📱 WHATSAPP CLOUD API (Meta)
# ──────────────────────────────────────────────
META_ACCESS_TOKEN=your_meta_permanent_access_token
META_PHONE_ID=your_whatsapp_phone_number_id
META_VERIFY_TOKEN=your_custom_webhook_verify_token

# ──────────────────────────────────────────────
# ⏰ CRON (Scheduled Reminders)
# ──────────────────────────────────────────────
CRON_SECRET=your_cron_secret_key

# ──────────────────────────────────────────────
# 🏠 IDEAL STACK (Local Ollama — Optional)
# ──────────────────────────────────────────────
# NEO4J_URI=bolt://localhost:7687
# NEO4J_USERNAME=neo4j
# NEO4J_PASSWORD=your_secure_password
```

### Build the Knowledge Base

Before the chatbot can answer medical questions, you must ingest your medical PDFs into the vector database:

```bash
# Place your medical PDF(s) in the project root (e.g., sample.pdf)
python scripts/build_knowledge.py
```

### Run Locally

```bash
# Terminal 1: Start the FastAPI Webhook Server
uvicorn main:app --host 0.0.0.0 --port 7860

# Terminal 2: Start the Message Queue Worker
python worker.py
```

### Run with Docker

```bash
# Build and run (Supervisor manages both processes automatically)
docker build -t arogya-mitra .
docker run -p 7860:7860 --env-file .env arogya-mitra
```

---

## 💬 Usage

Arogya Mitra is designed to be used via **WhatsApp**. Once deployed and connected to Meta's Cloud API:

![WhatsApp Interface Demo](link-to-demo-screenshot)

| Action | Example Message |
|---|---|
| 🩺 Ask a health question | *"What are the symptoms of dengue fever?"* |
| 🚨 Report an emergency | *"I have severe chest pain and can't breathe"* |
| 💊 Set a pill reminder | *"Remind me to take Metformin every day at 8 PM"* |
| ✅ Log medication taken | *"Taken"* or *"I just took my Aspirin"* |
| 📋 List active reminders | *"Show my reminders"* |
| ❌ Cancel a reminder | *"Cancel my Paracetamol reminder"* |
| 🗣️ Send a voice note | Tap the mic and speak naturally |
| 📍 Find nearby hospitals | Share your live location pin |
| 📖 View the user manual | *"Manual"* or *"Help"* |

---

## 📁 Project Structure

```
Medical-chatBot/
├── main.py                  # FastAPI server — WhatsApp webhook + cron endpoint
├── worker.py                # Redis queue consumer — processes messages via LangGraph
├── reminder_worker.py       # BullMQ worker — handles scheduled medication reminders
├── reminder.py              # Reminder utilities — fetch due reminders, format messages
│
├── chatBot/                 # 🧠 The AI Brain
│   ├── graph.py             # LangGraph workflow — wires all agents together
│   ├── nodes.py             # All 7 agent node implementations
│   ├── state.py             # AgentState & PatientProfile TypedDict definitions
│   └── tools.py             # External tools (OpenStreetMap hospital finder)
│
├── core/
│   └── llm_factory.py       # Dual-stack LLM factory (Groq Cloud ↔ Ollama Local)
│
├── database/
│   └── vector_store.py      # Supabase pgvector connection & retriever setup
│
├── ingestion/               # 📥 RAG Data Pipeline
│   ├── doc_parser.py        # Docling-powered PDF parsing with layout analysis
│   └── chunking.py          # Recursive text splitting + vector store upload
│
├── scripts/
│   ├── build_knowledge.py   # One-shot script to ingest PDFs into the vector DB
│   └── test_retrieval.py    # Retrieval sanity check
│
├── Dockerfile               # Production container (Python 3.11-slim + Supervisor)
├── supervisord.conf         # Process manager for FastAPI + Worker
├── requirements.txt         # Pip dependencies
├── pyproject.toml           # Project metadata (uv/pip compatible)
└── .env                     # Environment variables (not committed)
```

---

## 🤝 Contributing

Contributions are welcome and appreciated! Whether it's a bug fix, a new feature, or improved documentation — every PR helps.

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---
create a readme.md file and


Role: Act as an expert Open-Source Maintainer and Senior Technical Developer.

Task: Analyze this entire codebase, understand its architecture and purpose, and generate a comprehensive, production-ready README.md file tailored for GitHub.

Execution Steps:

Step 1: Codebase Deep-Dive
Scan the repository to understand the core functionality. Pay special attention to:

Entry points: How does the application start?

Architecture: Identify if this is a monolithic app, a multi-agent system, a RAG pipeline, etc. Look at how the components orchestrate.

Tech Stack: Extract the primary languages, frameworks, libraries, and tools used (e.g., Python, LangChain, LangGraph, local LLMs, database integrations).

Environment Variables: Identify all required .env variables needed to run the project.

Step 2: Gap Analysis & Clarification
Code doesn't always explain the "Why." Before writing the README, ask me up to 3 concise questions to fill in the gaps. For example:

What is the specific problem this project solves?

Who is the target audience?

Do you have a demo link, GIF, or logo I should leave a placeholder for?

(Pause and wait for my answers to these questions before proceeding to Step 3.)

Step 3: Generate the README.md
Once you have my answers, create the file using standard GitHub Markdown. Structure it as follows:

Title & Punchy Subtitle (Include relevant tech stack badges).

Overview: A clear explanation of what the project is and why it exists.

Key Features: Bullet points highlighting the main capabilities.

System Architecture: A brief, high-level technical summary of how the system works under the hood based on your analysis (e.g., how the agents interact or how the data flows).

Getting Started:

Prerequisites (what needs to be installed first).

Step-by-step installation commands (clone, install dependencies).

Configuration (clearly list the required environment variables).

How to run the application locally.

Usage: A brief example or command showing how a user interacts with the system.

Contributing & License: Standard boilerplate encouraging contributions and an MIT license placeholder.

Tone: Professional, technically accurate, and welcoming. Use emojis strategically for scannability, but keep it clean and developer-focused.
<div align="center">

**Built with ❤️ by [Harsh](https://github.com/githarshking)**

*Arogya Mitra — Because everyone deserves a Health Friend.*

</div>
