from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import List

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from sonobot.loaders.markdown_loader import MarkdownLoader
from sonobot.chunkers.section_chunker import SectionChunker, Chunk
from sonobot.embeddings.embedding_provider import EmbeddingProvider
from sonobot.vectordb.faiss_store import FAISSStore, VDoc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', required=True, help='Directory of Markdown files')
    ap.add_argument('--index', required=True, help='FAISS index directory')
    ap.add_argument('--chunk_size', type=int, default=int(os.getenv('CHUNK_SIZE', '1200')))
    ap.add_argument('--overlap', type=int, default=int(os.getenv('CHUNK_OVERLAP', '200')))
    args = ap.parse_args()

    loader = MarkdownLoader(Path(args.docs))
    sections = loader.load_dir(args.docs)

    chunker = SectionChunker(chunk_size=args.chunk_size, overlap=args.overlap)
    embedder = EmbeddingProvider()

    # chunk & collect
    chunks: List[Chunk] = []
    for s in sections:
        base_uid = f"{s.doc_id}-{abs(hash(s.path))%10_000}"
        chs = chunker.chunk(doc_id=s.doc_id, section_path=s.path, section_text=s.content, base_uid=base_uid)
        for c in chs:
            c.meta.update({'file': f"{s.doc_id}.md", 'section_path': s.path})
        chunks.extend(chs)

    # embeddings
    texts = [c.text for c in chunks]
    embs = embedder.embed(texts)

    # store
    store = FAISSStore(args.index, dim=embedder.dim)
    store.add(embs, [VDoc(c.id, c.text, c.meta) for c in chunks])
    store.save()

    print(f"Indexed {len(chunks)} chunks from {len(set([c.meta['file'] for c in chunks]))} files -> {args.index}")

if __name__ == '__main__':
    main()
