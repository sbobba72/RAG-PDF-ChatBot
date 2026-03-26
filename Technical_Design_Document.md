# Technical Design Document for RAG PDF ChatBot

**Author:** Sathish Bobba  
**Date:** March 23, 2026  
**Based on:** Capstone Case Study (Capstone Case Study.pptx)

## 1. Introduction

This technical design document outlines the architecture, tools, and implementation details for a Retrieval-Augmented Generation (RAG) based PDF ChatBot system. The design is derived from the Capstone Case Study, which focuses on building an intelligent chatbot capable of answering questions based on content extracted from PDF documents. The system must support both local Large Language Models (LLMs) via Ollama and API-based LLMs from providers such as OpenAI, Google, and Anthropic.

The primary goals are to ensure scalability, efficiency, and adherence to best practices while maximizing the use of free, open-source software. The target hardware includes an NVIDIA GPU with 8GB VRAM and 32GB RAM, but the system is designed to run on regular laptops with 8-12GB RAM using CPU mode with minimal config updates (e.g., switching to faiss-cpu and smaller models), accepting slower performance for broader accessibility.

## 2. System Architecture

### 2.1 High-Level Architecture

The system follows a modular RAG architecture consisting of the following components:

- **Data Ingestion Layer:** Handles PDF document upload, text extraction, and preprocessing.
- **Embedding and Vectorization Layer:** Converts text into vector embeddings for efficient retrieval.
- **Vector Database:** Stores embeddings for fast similarity search.
- **Retrieval Layer:** Queries the vector database to fetch relevant document chunks.
- **Generation Layer:** Uses LLMs to generate responses based on retrieved context.
- **User Interface Layer:** Provides a Streamlit-based web interface for interaction, allowing users to upload PDFs, select LLM modes and models, and engage in chat. Justified for its simplicity, real-time updates, and Python integration, aligning with best practices for rapid prototyping in AI applications.
- **Orchestration Layer:** Manages the flow between components, supporting both local and API-based LLMs.

### 2.2 Data Flow

1. User uploads PDF documents.
2. Text is extracted and chunked into manageable pieces.
3. Chunks are embedded using a pre-trained model.
4. Embeddings are stored in a vector database.
5. User queries are embedded and used to retrieve similar chunks.
6. Retrieved chunks are passed as context to the LLM for response generation.
7. Response is returned to the user.

### 2.3 LLM Integration Modes

- **Local Mode (Ollama):** Runs models locally on the GPU for privacy and cost-efficiency.
- **API Mode:** Leverages cloud-based LLMs for higher performance and access to latest models.

The system allows switching between modes dynamically based on user preference or resource availability.

## 3. Hardware Requirements and Justification

- **GPU:** NVIDIA with 8GB VRAM – Primary target for accelerating local LLM inference and embedding computations. Ollama supports CUDA, enabling GPU utilization for models like Llama 3. For broader compatibility, CPU mode remains a fallback (slower) option, but the design emphasizes GPU as the preferred production configuration.
- **RAM:** 8-12GB minimum (32GB recommended) – Sufficient for loading smaller models or using API mode. Justified as it allows running on standard laptops with minimal config updates; larger RAM improves speed for local inference and document processing.
- **CPU:** Multi-core processor (e.g., Intel i7 or equivalent) – Supports parallel processing for text extraction and embedding.
- **Storage:** SSD with at least 100GB free space – For storing models, vector databases, and document caches.

This hardware setup aligns with best practices for AI workloads, prioritizing GPU acceleration for inference tasks as per NVIDIA's recommendations for deep learning applications.

## 4. Software Stack

- **Operating System:** Windows 10/11 – As specified in the environment, with support for NVIDIA drivers and Python development.
- **Programming Language:** Python 3.11+ – Chosen for its extensive ecosystem in AI/ML, simplicity, and support for async operations. Latest best practice for RAG systems.
- **Containerization:** Docker – For isolating environments, ensuring reproducibility, and simplifying deployment. Free and open-source.
- **Version Control:** Git – For code management and collaboration.

## 5. Tools and Packages

### 5.1 Core Libraries

- **LangChain (Python library):** Framework for building RAG applications. Justified as it provides modular components for document loading, text splitting, embeddings, and LLM integration. Open-source, widely adopted in the industry for its flexibility and best practices in chaining operations.
- **LlamaIndex (formerly GPT Index):** Alternative or complementary to LangChain for indexing and querying. Justified for its focus on retrieval-augmented workflows, supporting both local and API LLMs seamlessly.
- **PyPDF2 or pdfplumber:** For PDF text extraction. Justified as they are lightweight, open-source, and handle various PDF formats reliably. pdfplumber is preferred for better handling of complex layouts.
- **Sentence Transformers (via Hugging Face):** For generating embeddings. Justified as it provides state-of-the-art models like 'all-MiniLM-L6-v2', optimized for semantic search. Free and open-source, with GPU acceleration support.
- **FAISS or ChromaDB:** Vector database. FAISS (Facebook AI Similarity Search) is chosen for its efficiency and GPU support (via faiss-gpu), but faiss-cpu works on regular laptops with 8-12GB RAM for acceptable performance. Justified for high-performance similarity search in large datasets, aligning with best practices for RAG systems. ChromaDB as an open-source alternative for simplicity and CPU-only operation.
- **Streamlit or Gradio:** For the user interface. Streamlit is selected for its ease of use in building web apps with interactive widgets for LLM selection. Justified as it's Python-based, open-source, and supports real-time interactions without complex frontend development. Includes dropdowns for choosing between Ollama (local) or API modes, with sub-options for specific models.

### 5.2 LLM-Specific Tools

- **Ollama:** For local LLM deployment. Justified as it's free, open-source, and optimized for running models like Llama, Mistral on local hardware with GPU acceleration. Supports quantization to fit models within 8GB VRAM.
- **OpenAI API (openai Python library):** For API-based LLM. Justified for access to GPT models, widely used in production. Paid service, but integrated for flexibility.
- **Google Generative AI (google-generativeai library):** For Gemini models. Justified for multimodal capabilities if needed, though focused on text here.
- **Anthropic Claude (anthropic library):** For Claude models. Justified for strong reasoning and safety features.

### 5.3 Additional Tools

- **Hugging Face Transformers:** For custom model loading if needed. Justified as the central hub for open-source models.
- **NVIDIA CUDA Toolkit:** For GPU acceleration. Justified as it enables cuDNN and cuBLAS optimizations for PyTorch/TensorFlow backends used in embeddings and local inference.
- **Poetry or pip:** For dependency management. Poetry is preferred for its lockfile and virtual environment management, following Python best practices.

All tools are selected for being free and open-source where possible, with justifications based on community adoption, performance benchmarks, and alignment with latest AI best practices (e.g., from papers on RAG like "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks").

## 6. Installation Steps

### 6.1 Prerequisites

1. Install Python 3.11+ from python.org. Verify with `python --version`.
2. Install Git from git-scm.com.
3. Install Docker Desktop from docker.com (for containerized deployment).
4. Install NVIDIA drivers and CUDA Toolkit 12.x from nvidia.com. Ensure GPU is recognized with `nvidia-smi`.

### 6.2 Core Setup

1. Clone the project repository: `git clone <repo-url>`.
2. Create a virtual environment: `python -m venv venv` and activate with `venv\Scripts\activate`.
3. Install dependencies: `pip install langchain llama-index pypdf2 sentence-transformers faiss-cpu streamlit ollama openai google-generativeai anthropic`.
4. For GPU support in FAISS (optional for laptops): Install `faiss-gpu` instead of `faiss-cpu`.

### 6.3 Ollama Setup

1. Download and install Ollama from ollama.ai.
2. Pull a model: `ollama pull llama3:8b` (quantized for 8GB VRAM) or smaller models like `phi3:3.8b` for 8-12GB RAM laptops.
3. Verify: `ollama list`.

### 6.4 API Setup

1. Obtain API keys from OpenAI, Google, and Anthropic dashboards.
2. Set environment variables: `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`.

### 6.5 Vector Database Setup

1. For FAISS: No additional setup; it's library-based.
2. For ChromaDB: `pip install chromadb` and initialize in code.

### 6.6 UI Setup

1. Run Streamlit app: `streamlit run app.py`.
2. The UI includes:
   - PDF upload functionality.
   - Dropdown to select LLM mode: Ollama (Local) or API.
   - For Ollama: Dropdown with 2-3 model options (e.g., Llama 3, Mistral, Phi).
   - For API: Dropdown with 3 options (OpenAI GPT, Google Gemini, Anthropic Claude).
   - Chat interface for querying the bot.

Follow these steps in order, testing each component. Use Docker for production to isolate dependencies.

## 7. LLM Integration Details

### 7.1 Local (Ollama)

- Models: 2-3 options such as Llama 3 (8B), Mistral (7B), and Phi-3 (3.8B) – Justified for their performance on conversational tasks, open-source nature, and compatibility with 8GB VRAM via quantization.
- Integration: Via Ollama's REST API or Python client. GPU acceleration enabled by default.
- Best Practice: Use quantization (e.g., 4-bit) to fit within VRAM limits.

### 7.2 API-Based

- Options: 3 providers – OpenAI (GPT-4), Google (Gemini), Anthropic (Claude) – Justified for diversity in model capabilities, cost, and ethical considerations.
- Integration: Using respective SDKs with rate limiting and error handling.
- Justification: Provides access to cutting-edge models without local hardware constraints.

Switching logic: UI-based selection via Streamlit dropdowns, with configuration file fallback and automatic switch to API if local fails.

## 8. Best Practices Implemented

- **Modularity:** Component-based design for easy maintenance.
- **Async Processing:** Use asyncio for non-blocking operations in Python.
- **Security:** API keys stored securely; no data persistence without encryption.
- **Scalability:** Vector databases support indexing large document sets.
- **Testing:** Unit tests for each module using pytest.
- **Documentation:** Inline code docs and this design document.
- **Open-Source Focus:** Maximizes community support and cost savings.
- **Latest Standards:** Based on 2023-2025 AI research, e.g., efficient RAG from Microsoft and Google papers.

## 9. Justification Summary

Every tool and design choice is justified by its alignment with open-source availability, performance on the given hardware, and industry best practices for RAG systems. The architecture ensures flexibility between local and cloud LLMs, prioritizing efficiency and user privacy. No proprietary software is used unless necessary for API access, and all selections are based on benchmarks from sources like Hugging Face leaderboards and academic papers referenced in the Capstone Case Study.