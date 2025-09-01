# Test Document

This is a test document for SonoBot.

## Introduction

SonoBot is a Markdown-first RAG system designed for technical documentation.

### Features

- Section-aware chunking
- Hybrid retrieval (dense + BM25)
- Multiple LLM backends
- Streamlit UI

## Installation

To install SonoBot:

```bash
pip install -r requirements.txt
```

### Configuration

Create a `.env` file:

```
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=1200
```

## Usage

### Building the Index

Run the indexer:

```bash
python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss
```

### Running the UI

Start the Streamlit app:

```bash
streamlit run src/sonobot/app/streamlit_app.py
```

## API Reference

| Function | Description | Parameters |
|----------|-------------|------------|
| `load_file()` | Load a markdown file | `path: Path` |
| `chunk()` | Chunk text into sections | `text: str, size: int` |
| `embed()` | Generate embeddings | `texts: List[str]` |

## Troubleshooting

### Common Issues

1. **Import Error**: Make sure all dependencies are installed
2. **Index Not Found**: Build the index first using the CLI
3. **Memory Issues**: Reduce chunk size in configuration

### Performance Tips

- Use smaller embedding models for faster processing
- Adjust chunk size based on your document structure
- Enable BM25 for better lexical matching
