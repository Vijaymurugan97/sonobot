# Sample Documentation

This is a sample documentation file for testing SonoBot.

## Getting Started

Welcome to our documentation system! This guide will help you understand how to use our platform effectively.

### Prerequisites

Before you begin, make sure you have:

- Python 3.8 or higher
- Basic understanding of Markdown
- Access to the documentation repository

## Features

Our system provides several key features:

### Document Processing

The system can handle various types of content:

```python
def process_document(content):
    """Process a markdown document."""
    sections = parse_sections(content)
    chunks = create_chunks(sections)
    return chunks
```

### Search Capabilities

| Feature | Description | Status |
|---------|-------------|--------|
| Semantic Search | AI-powered content search | ✅ Active |
| Keyword Search | Traditional text matching | ✅ Active |
| Hybrid Search | Combined semantic + keyword | ✅ Active |

## Configuration

To configure the system, create a `.env` file:

```bash
# Embedding settings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=1200

# Search settings
TOP_K=6
HYBRID_BM25_WEIGHT=0.35
```

### Advanced Settings

For advanced users, additional configuration options are available:

- **Reranking**: Enable cross-encoder reranking for improved precision
- **Custom Models**: Use your own embedding models
- **Batch Processing**: Configure batch sizes for optimal performance

## API Reference

### Core Functions

#### `load_documents(path)`

Load documents from a specified directory.

**Parameters:**
- `path` (str): Directory path containing markdown files

**Returns:**
- List of processed document sections

#### `create_index(documents)`

Create a searchable index from documents.

**Parameters:**
- `documents` (List): Processed document sections

**Returns:**
- FAISS index object

## Troubleshooting

### Common Issues

1. **Memory Errors**
   - Reduce chunk size in configuration
   - Use smaller embedding models
   - Process documents in batches

2. **Search Quality Issues**
   - Adjust BM25 weight for hybrid search
   - Enable reranking for better precision
   - Fine-tune chunk overlap settings

3. **Performance Problems**
   - Use GPU acceleration if available
   - Optimize batch sizes
   - Consider using quantized models

### Getting Help

If you encounter issues:

1. Check the troubleshooting guide above
2. Review the configuration settings
3. Consult the API documentation
4. Contact support if problems persist
