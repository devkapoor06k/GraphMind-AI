
# GraphMind AI

### Don't just retrieve knowledge. Connect it.

GraphMind AI is an AI-powered document intelligence platform that transforms unstructured PDF documents into interactive knowledge graphs and generates evidence-grounded answers using graph-enhanced Retrieval-Augmented Generation (RAG).

Instead of relying solely on vector similarity search, GraphMind combines semantic retrieval with connected entity relationships to provide additional context to the language model.

---

## Key Features

- Automated PDF text extraction and document chunking.
- LLM-powered entity and relationship extraction.
- Dynamic knowledge graph construction using NetworkX.
- Interactive graph visualization using PyVis.
- Semantic vector search using ChromaDB.
- Graph-based context expansion.
- Evidence-grounded question answering.
- Page and chunk-level source references.
- Downloadable interactive knowledge graphs.
- Modern Streamlit dashboard.
- Optional LangSmith tracing and observability.

---

## System Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[Text Extraction]
    B --> C[Document Chunking]

    C --> D[LLM Relationship Extraction]
    C --> E[Hugging Face Embeddings]

    D --> F[Pydantic Validation]
    F --> G[NetworkX Knowledge Graph]
    G --> H[PyVis Visualization]

    E --> I[ChromaDB Vector Store]

    J[User Question] --> K[Semantic Search]
    I --> K
    K --> L[Graph Context Expansion]
    G --> L

    L --> M[Combined Context]
    K --> M
    M --> N[LLM Answer Generation]
    N --> O[Answer and Source References]
```

---

## How It Works

### 1. Document Processing

The uploaded PDF is converted into text while preserving page metadata. The extracted text is divided into smaller overlapping chunks for efficient retrieval.

### 2. Knowledge Graph Construction

The language model extracts factual relationships in the form of structured triples:

```text
Source Entity → Relationship → Target Entity
```

For example:

```text
Deep Learning → is a subset of → Machine Learning
Machine Learning → is a subset of → Artificial Intelligence
Deep Learning → uses → Neural Networks
```

Pydantic validates the generated structure, and NetworkX constructs a directed knowledge graph.

### 3. Vector Embeddings

Document chunks are converted into numerical embeddings using the Hugging Face sentence-transformers model.

These embeddings are indexed in ChromaDB for semantic similarity search.

### 4. Graph-Enhanced Retrieval

When a user asks a question:

1. Semantic search retrieves up to three relevant document chunks.
2. Related entities are identified from the knowledge graph.
3. Connected relationships are retrieved through one-hop context expansion.
4. Additional supporting document chunks are collected.
5. Text evidence and graph relationships are combined.

### 5. Answer Generation

The combined context is passed to the language model, which is instructed to generate an answer using the retrieved evidence and provide source references.

---

## Traditional RAG vs GraphMind

| Traditional RAG | GraphMind AI |
|---|---|
| Vector-based retrieval | Vector and graph-based retrieval |
| Document chunks | Document chunks and entity relationships |
| Semantic similarity | Semantic similarity and graph connectivity |
| Text-oriented exploration | Interactive knowledge exploration |
| Retrieved text context | Combined graph and text context |

GraphMind is designed to provide additional connected context. Improvements in answer quality have not yet been established through formal comparative benchmarking.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | LLM orchestration |
| Groq | LLM inference |
| GPT-OSS-20B | Relationship extraction and answer generation |
| Hugging Face | Text embeddings |
| ChromaDB | Vector database |
| NetworkX | Knowledge graph construction |
| PyVis | Interactive visualization |
| Pydantic | Structured output validation |
| PyPDF | PDF text extraction |
| Streamlit | User interface |
| LangSmith | Optional tracing and monitoring |
| uv | Environment and dependency management |

---

## Technical Configuration

| Parameter | Value |
|---|---|
| Default LLM | openai/gpt-oss-20b |
| Embedding model | all-MiniLM-L6-v2 |
| Chunk size | 1000 characters |
| Chunk overlap | 150 characters |
| Initial vector retrieval | Up to 3 chunks |
| Graph context expansion | One-hop |
| Maximum retrieved relationships | 10 |
| LLM temperature | 0 |

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/devkapoor06k/GraphMind-AI.git
cd GraphMind-AI
```

### 2. Create a virtual environment using uv

```bash
uv venv GraphMind --python 3.11
```

### 3. Activate the environment

Windows Command Prompt:

```cmd
GraphMind\Scripts\activate.bat
```

Windows PowerShell:

```powershell
.\GraphMind\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source GraphMind/bin/activate
```

### 4. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

LANGSMITH_TRACING=false
```

Get your Groq API key from:

https://console.groq.com/keys

LangSmith tracing can optionally be configured with your own API key and tracing destination.

Never commit your actual API keys to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

---

## Usage

1. Upload a text-based PDF document.
2. Generate the knowledge graph.
3. Explore extracted entities and relationships.
4. Navigate to the Ask AI section.
5. Enter a question about the document.
6. View the generated answer and supporting evidence.
7. Download the interactive knowledge graph if needed.

---

## Application Screenshots

## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Interactive Knowledge Graph
![Knowledge Graph](screenshots/knowledge_graph.png)

### AI Question Answering
![AI Answer](screenshots/ai_answer.png)

## Project Structure

```text
GraphMind-AI/
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

---

## Current Limitations

- Processes one PDF document at a time.
- Requires readable text rather than scanned image-only PDFs.
- Extracted relationships depend on LLM output quality.
- Graph expansion is currently limited to one hop.
- Generated answers and citations may require verification.
- Formal retrieval and answer-quality benchmarks are not yet published.
- Uploaded document content is processed by the configured LLM provider.

---

## Future Improvements

- Multi-document knowledge graphs.
- Multi-hop graph retrieval.
- Entity normalization and deduplication.
- Question-based graph highlighting.
- Advanced retrieval and reranking.
- Automated RAG evaluation using LangSmith.
- Persistent graph storage.
- FastAPI backend and React frontend.

---

## Author

**Dev Kapoor**

GitHub: https://github.com/devkapoor06k

---

If you find this project interesting, consider giving the repository a star.
