# SonoBot Architecture

## Overview

SonoBot is a complete Markdown-first RAG (Retrieval-Augmented Generation) system designed for technical documentation. It provides section-aware processing, hybrid search, and multiple LLM backend support.

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Markdown      │    │   Chunking      │    │   Embeddings    │
│   Loader        │───▶│   System        │───▶│   Provider      │
│                 │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Document      │    │   Section       │    │   Vector        │
│   Sections      │    │   Chunks        │    │   Embeddings    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                       │
                                                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   RAG           │    │   FAISS         │
│   UI            │◀───│   Pipeline      │◀───│   Vector DB     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                       ▲
                                ▼                       │
                       ┌─────────────────┐    ┌─────────────────┐
                       │   LLM           │    │   Hybrid        │
                       │   Generator     │    │   Retriever     │
                       └─────────────────┘    └─────────────────┘
```

## Core Components

### 1. Markdown Loader (`loaders/markdown_loader.py`)

**Purpose**: Parse Markdown files while preserving structure
**Key Features**:
- Section-aware parsing using heading hierarchy
- Preserves code blocks and tables as atomic units
- Maintains document structure metadata

**Classes**:
- `MDSection`: Represents a document section with metadata
- `MarkdownLoader`: Main loader class

### 2. Section Chunker (`chunkers/section_chunker.py`)

**Purpose**: Split sections into manageable chunks for embedding
**Key Features**:
- Respects code blocks and table boundaries
- Configurable chunk size and overlap
- Maintains section context in metadata

**Classes**:
- `Chunk`: Represents a text chunk with metadata
- `SectionChunker`: Main chunking logic

### 3. Embedding Provider (`embeddings/embedding_provider.py`)

**Purpose**: Generate vector embeddings for text chunks
**Key Features**:
- Uses sentence-transformers by default
- Configurable model selection
- Batch processing for efficiency

**Classes**:
- `EmbeddingProvider`: Handles embedding generation

### 4. Vector Database (`vectordb/faiss_store.py`)

**Purpose**: Store and search vector embeddings
**Key Features**:
- FAISS-based similarity search
- Persistent storage with metadata
- Cosine similarity with normalized vectors

**Classes**:
- `VDoc`: Vector document representation
- `FAISSStore`: Main vector database interface

### 5. Hybrid Retriever (`retriever/retriever.py`)

**Purpose**: Combine dense and sparse retrieval methods
**Key Features**:
- Dense retrieval using embeddings
- Sparse retrieval using BM25
- Score fusion for optimal results

**Classes**:
- `Retriever`: Main retrieval interface

### 6. LLM Generator (`rag/generator.py`)

**Purpose**: Generate answers using retrieved context
**Key Features**:
- Multiple backend support (OpenAI, GPT4All, llama.cpp)
- Context-aware prompt engineering
- Citation generation

**Classes**:
- `LLMGenerator`: Main generation interface

### 7. RAG Pipeline (`rag/pipeline.py`)

**Purpose**: Orchestrate the complete RAG workflow
**Key Features**:
- End-to-end query processing
- Context preparation and formatting
- Response generation with sources

**Classes**:
- `RAGPipeline`: Main pipeline orchestrator

## Data Flow

1. **Indexing Phase**:
   ```
   Markdown Files → Loader → Sections → Chunker → Chunks → Embedder → Vectors → FAISS Store
   ```

2. **Query Phase**:
   ```
   User Query → Retriever → Relevant Chunks → Generator → Answer + Citations
   ```

## Configuration

The system is highly configurable through environment variables:

### Embedding Settings
- `EMBEDDING_MODEL`: Model for generating embeddings
- `EMBEDDING_DIM`: Embedding dimension

### Chunking Settings
- `CHUNK_SIZE`: Maximum chunk size in characters
- `CHUNK_OVERLAP`: Overlap between chunks

### Retrieval Settings
- `TOP_K`: Number of chunks to retrieve
- `HYBRID_BM25_WEIGHT`: Weight for BM25 vs dense retrieval

### Generation Settings
- `GEN_BACKEND`: LLM backend (local-llama, gpt4all, openai)
- Model-specific settings for each backend

## Usage Patterns

### 1. Initial Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env

# Add documents
cp your-docs/*.md data/docs/

# Build index
python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss
```

### 2. Running the UI
```bash
streamlit run src/sonobot/app/streamlit_app.py
```

### 3. Programmatic Usage
```python
from sonobot.embeddings.embedding_provider import EmbeddingProvider
from sonobot.vectordb.faiss_store import FAISSStore
from sonobot.retriever.retriever import Retriever
from sonobot.rag.pipeline import RAGPipeline

# Load components
embedder = EmbeddingProvider()
store = FAISSStore("indices/faiss", embedder.dim)
store.load()
retriever = Retriever(store, embedder)
pipeline = RAGPipeline(retriever)

# Query
result = pipeline.answer("How do I configure the system?")
print(result['answer'])
```

## Extension Points

### Custom Embedding Models
Modify `EmbeddingProvider` to use different models:
```python
embedder = EmbeddingProvider("your-custom-model")
```

### Custom Chunking Strategies
Extend `SectionChunker` for domain-specific chunking:
```python
class CustomChunker(SectionChunker):
    def _split_blocks(self, text):
        # Custom splitting logic
        pass
```

### Custom LLM Backends
Add new backends to `LLMGenerator`:
```python
class LLMGenerator:
    def __init__(self):
        if self.backend == 'your-backend':
            # Initialize your backend
            pass
```

## Performance Considerations

### Memory Usage
- Embedding models: ~500MB-2GB depending on model size
- FAISS index: ~4 bytes per dimension per document
- LLM models: 1GB-20GB+ depending on model size

### Speed Optimization
- Use GPU acceleration for embeddings when available
- Batch process documents during indexing
- Consider quantized models for faster inference
- Tune chunk sizes based on your use case

### Scalability
- FAISS supports billions of vectors
- Consider distributed setups for very large document collections
- Use incremental indexing for frequently updated documents

## Security Considerations

- Sanitize user inputs before processing
- Use environment variables for API keys
- Consider access controls for sensitive documents
- Validate file uploads in production deployments

## Monitoring and Evaluation

The system includes evaluation utilities:
- Retrieval quality metrics (Recall@K)
- Generation quality metrics (Groundedness)
- Custom evaluation datasets

Use these to monitor and improve system performance over time.
