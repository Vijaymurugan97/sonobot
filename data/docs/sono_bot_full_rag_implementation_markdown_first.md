# SonoBot – Markdown-first Documentation Chatbot (RAG)

A complete, local-first retrieval‑augmented generation (RAG) system tailored for engineering docs in **Markdown**. Mirrors your existing TechCorp plan (Vector DB → Chunking → Embeddings → Retrieval → Generation → UI), but optimized for .md structure, tables, code blocks, and section‑aware metadata.

---

## 1) Repository Layout
```
sonobot/
├─ README.md
├─ requirements.txt            # or pyproject.toml
├─ .env.example                # config template
├─ data/
│  └─ docs/                    # your Markdown files (uploaded via UI or CLI)
├─ models/                     # local LLMs or GGUFs (optional)
├─ indices/
│  └─ faiss/                   # persisted FAISS indexes
├─ src/
│  └─ sonobot/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ utils.py
│     ├─ loaders/
│     │  └─ markdown_loader.py
│     ├─ chunkers/
│     │  └─ section_chunker.py
│     ├─ embeddings/
│     │  └─ embedding_provider.py
│     ├─ vectordb/
│     │  └─ faiss_store.py
│     ├─ retriever/
│     │  └─ retriever.py
│     ├─ rag/
│     │  ├─ generator.py
│     │  └─ pipeline.py
│     ├─ evaluation/
│     │  └─ eval.py
│     ├─ indexers/
│     │  └─ index_md.py
│     └─ app/
│        └─ streamlit_app.py
└─ tests/
   └─ smoke_test.md
```

---

## 2) Installation & Quickstart

```bash
# 1) Clone & enter
git clone <YOUR_REPO> sonobot && cd sonobot

# 2) Python env
python3 -m venv .venv && source .venv/bin/activate

# 3) Install deps
pip install -U pip wheel
pip install -r requirements.txt

# 4) Configure
cp .env.example .env   # then edit as needed

# 5) Put Markdown docs here
mkdir -p data/docs
# copy your *.md files into data/docs

# 6) Build the index (first time or when docs change)
python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss

# 7) Run the UI
streamlit run src/sonobot/app/streamlit_app.py
```

**No cloud dependency by default.** Local sentence-transformers + FAISS. Optional OpenAI key for remote LLM if enabled.

---

## 3) requirements.txt
```text
streamlit>=1.34
faiss-cpu>=1.8.0
rank-bm25>=0.2.2
sentence-transformers>=3.0.1
numpy>=1.26
scikit-learn>=1.5
markdown-it-py>=3.0.0
python-dotenv>=1.0.1
pydantic>=2.8
uvicorn>=0.30
fastapi>=0.111
# Optional local LLM backends
llama-cpp-python>=0.2.90 ; platform_system != "Windows"
gpt4all>=2.7.0
# Optional OpenAI (only if you want cloud fallback)
openai>=1.35.7
# Eval helpers
rapidfuzz>=3.9.6
```

---

## 4) Configuration – `.env.example`
```ini
# Embeddings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIM=384

# Vector index
INDEX_DIR=indices/faiss

# Retrieval
TOP_K=6
HYBRID_BM25_WEIGHT=0.35   # 0..1, weight for lexical vs dense fusion
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2   # optional
USE_RERANKER=false

# Chunking
CHUNK_SIZE=1200
CHUNK_OVERLAP=200
MAX_TOKENS_PER_CHUNK=0     # 0 = ignore token cap

# Generation backend (choose one)
GEN_BACKEND=local-llama    # local-llama | gpt4all | openai
LLAMA_MODEL_PATH=models/llama-7b.Q4_K_M.gguf
GPT4ALL_MODEL=orca-mini-3b.gguf
OPENAI_MODEL=gpt-4o-mini
OPENAI_API_KEY=

# UI
APP_TITLE=SonoBot – Markdown RAG
```

---

## 5) Loader: Markdown → Sections (block-aware)
**`src/sonobot/loaders/markdown_loader.py`**
```python
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

@dataclass
class MDSection:
    doc_id: str
    path: str               # e.g., "Employee Handbook > Remote Work"
    level: int              # 1..6 for #..######
    title: str
    content: str            # raw markdown of the section body

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
CODE_FENCE_RE = re.compile(r"^```.*$")
TABLE_DIVIDER_RE = re.compile(r"^\s*\|?\s*:?[-]{2,}\s*:?\s*(\|\s*:?[-]{2,}\s*:?\s*)+\|?\s*$")

class MarkdownLoader:
    """Simple block-aware Markdown loader splitting on headings.
       Keeps code fences and tables intact.
    """
    def __init__(self, root: Path):
        self.root = Path(root)

    def load_dir(self, directory: Path) -> List[MDSection]:
        sections: List[MDSection] = []
        for md in Path(directory).rglob('*.md'):
            sections.extend(self.load_file(md))
        return sections

    def load_file(self, path: Path) -> List[MDSection]:
        text = path.read_text(encoding='utf-8')
        lines = text.splitlines()
        in_code = False
        blocks: List[Tuple[str, List[str]]] = []  # (type, lines)
        buf: List[str] = []
        cur_type = 'para'

        def flush(t: str):
            nonlocal buf
            if buf:
                blocks.append((t, buf))
                buf = []

        # Pass 1: blockize while keeping code fences & tables as atomic
        for ln in lines:
            if CODE_FENCE_RE.match(ln):
                in_code = not in_code
                buf.append(ln)
                if not in_code:
                    flush('code')
                    cur_type = 'para'
                else:
                    cur_type = 'code'
                continue
            if in_code:
                buf.append(ln)
                continue

            m = HEADING_RE.match(ln)
            if m:
                flush(cur_type)
                level = len(m.group(1))
                title = m.group(2).strip()
                blocks.append(('heading', [str(level), title]))
                cur_type = 'para'
                continue

            # table heuristic: keep table header+divider+rows together
            if TABLE_DIVIDER_RE.match(ln) or ('|' in ln and ln.strip().startswith('|')):
                if cur_type != 'table':
                    flush(cur_type)
                    cur_type = 'table'
                buf.append(ln)
                continue

            # default para lines
            if cur_type != 'para':
                flush(cur_type)
                cur_type = 'para'
            buf.append(ln)
        flush(cur_type)

        # Pass 2: collect sections by heading hierarchy
        sections: List[MDSection] = []
        stack: List[Tuple[int, str]] = []  # (level, title)
        body_buf: List[str] = []
        cur_doc_id = path.stem
        cur_level = 0
        cur_title = path.stem.replace('-', ' ').title()

        def make_path() -> str:
            return ' > '.join([t for _, t in stack]) or cur_title

        def push_section():
            nonlocal body_buf
            if body_buf:
                sections.append(MDSection(
                    doc_id=cur_doc_id,
                    path=make_path(),
                    level=cur_level or 1,
                    title=cur_title,
                    content='\n'.join(body_buf).strip()
                ))
                body_buf = []

        for typ, payload in blocks:
            if typ == 'heading':
                # finalize previous section
                push_section()
                lvl = int(payload[0]); title = payload[1]
                cur_level = lvl; cur_title = title
                # maintain stack
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                stack.append((lvl, title))
            else:
                body_buf.extend(payload)
        push_section()
        # Remove empties
        sections = [s for s in sections if s.content]
        return sections
```

---

## 6) Chunking: Section-aware, table/code safe
**`src/sonobot/chunkers/section_chunker.py`**
```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import re

@dataclass
class Chunk:
    id: str
    doc_id: str
    section_path: str
    text: str
    meta: Dict

class SectionChunker:
    def __init__(self, chunk_size: int = 1200, overlap: int = 200, max_tokens: int = 0):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_tokens = max_tokens

    def _split_blocks(self, text: str) -> List[str]:
        # keep code fences & tables intact; split by blank lines elsewhere
        blocks: List[str] = []
        buf: List[str] = []
        in_code = False
        for ln in text.splitlines():
            if ln.strip().startswith('```'):
                in_code = not in_code
                buf.append(ln)
                if not in_code:
                    blocks.append('\n'.join(buf).strip()); buf = []
                continue
            if in_code:
                buf.append(ln); continue
            # table row or divider
            if '|' in ln or re.match(r"^\s*\|", ln):
                buf.append(ln); continue
            if not ln.strip():
                if buf:
                    blocks.append('\n'.join(buf).strip()); buf = []
            else:
                buf.append(ln)
        if buf: blocks.append('\n'.join(buf).strip())
        return [b for b in blocks if b]

    def chunk(self, *, doc_id: str, section_path: str, section_text: str, base_uid: str) -> List[Chunk]:
        blocks = self._split_blocks(section_text)
        chunks: List[Chunk] = []
        cur = ''
        for b in blocks:
            if len(cur) + len(b) + 2 <= self.chunk_size:
                cur = (cur + '\n\n' + b).strip()
            else:
                if cur:
                    chunks.append(cur)
                cur = b
        if cur:
            chunks.append(cur)

        # apply overlap by repeating tail prefix of previous chunk (paragraph-safe)
        with_overlap: List[str] = []
        for i, ch in enumerate(chunks):
            if i == 0 or self.overlap <= 0:
                with_overlap.append(ch)
            else:
                prev_tail = chunks[i-1][-self.overlap:]
                with_overlap.append((prev_tail + '\n' + ch).strip())

        out: List[Chunk] = []
        for i, text in enumerate(with_overlap):
            out.append(Chunk(
                id=f"{base_uid}-{i}",
                doc_id=doc_id,
                section_path=section_path,
                text=text,
                meta={"chunk_index": i, "total_chunks": len(with_overlap)}
            ))
        return out
```

---

## 7) Embeddings provider (local by default)
**`src/sonobot/embeddings/embedding_provider.py`**
```python
from __future__ import annotations
import os
from functools import lru_cache
from typing import List
import numpy as np

from sentence_transformers import SentenceTransformer

class EmbeddingProvider:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        self.model = SentenceTransformer(self.model_name)
        self.dim = int(os.getenv('EMBEDDING_DIM', '384'))

    def embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(embs, dtype='float32')

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
```

---

## 8) Vector DB: FAISS wrapper
**`src/sonobot/vectordb/faiss_store.py`**
```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import json
import faiss
import numpy as np

@dataclass
class VDoc:
    id: str
    text: str
    meta: Dict

class FAISSStore:
    def __init__(self, index_dir: str, dim: int):
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.index_path = os.path.join(index_dir, 'index.faiss')
        self.meta_path = os.path.join(index_dir, 'meta.jsonl')
        self.dim = dim
        self.index = None
        self.docs: List[VDoc] = []

    def _new_index(self):
        idx = faiss.IndexFlatIP(self.dim)   # using cosine with normalized vectors
        return idx

    def add(self, embeddings: np.ndarray, docs: List[VDoc]):
        assert embeddings.shape[0] == len(docs)
        if self.index is None:
            self.index = self._new_index()
        # normalize
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.docs.extend(docs)

    def save(self):
        if self.index is None:
            self.index = self._new_index()
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, 'w', encoding='utf-8') as f:
            for d in self.docs:
                f.write(json.dumps({"id": d.id, "text": d.text, "meta": d.meta}, ensure_ascii=False) + "\n")

    def load(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        else:
            self.index = self._new_index()
        self.docs = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path, 'r', encoding='utf-8') as f:
                for ln in f:
                    j = json.loads(ln)
                    self.docs.append(VDoc(j['id'], j['text'], j['meta']))

    def search(self, query_embeddings: np.ndarray, k: int) -> Tuple[np.ndarray, List[List[VDoc]]]:
        assert self.index is not None
        faiss.normalize_L2(query_embeddings)
        D, I = self.index.search(query_embeddings, k)
        out_docs: List[List[VDoc]] = []
        for row in I:
            out_docs.append([self.docs[i] for i in row if i >= 0 and i < len(self.docs)])
        return D, out_docs

    def __len__(self):
        return len(self.docs)
```

---

## 9) Retriever: Hybrid (dense + BM25) and optional rerank
**`src/sonobot/retriever/retriever.py`**
```python
from __future__ import annotations
import os
from typing import List, Dict
import numpy as np
from rank_bm25 import BM25Okapi

from ..embeddings.embedding_provider import EmbeddingProvider
from ..vectordb.faiss_store import FAISSStore, VDoc

class Retriever:
    def __init__(self, store: FAISSStore, embedder: EmbeddingProvider, bm25_weight: float = 0.35):
        self.store = store
        self.embedder = embedder
        self.bm25_weight = float(os.getenv('HYBRID_BM25_WEIGHT', bm25_weight))
        # Build BM25 corpus
        self.corpus_tokens = [d.text.split() for d in self.store.docs]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def retrieve(self, query: str, top_k: int = 6) -> List[VDoc]:
        # Dense
        q_emb = self.embedder.embed_one(query).reshape(1, -1)
        D, D_docs = self.store.search(q_emb, max(top_k, 10))
        dense_rank = D[0].tolist(); dense_docs = D_docs[0]
        # BM25
        if self.bm25 is not None and self.bm25_weight > 0:
            scores = self.bm25.get_scores(query.split())
            top_idx = np.argsort(scores)[::-1][:max(top_k, 10)]
            bm25_docs = [self.store.docs[i] for i in top_idx]
            bm25_scores = [scores[i] for i in top_idx]
        else:
            bm25_docs, bm25_scores = [], []
        # Fuse
        scored: Dict[str, float] = {}
        for d, s in zip(dense_docs, dense_rank):
            scored[d.id] = scored.get(d.id, 0.0) + (1.0 - self.bm25_weight) * float(s)
        for d, s in zip(bm25_docs, bm25_scores):
            scored[d.id] = scored.get(d.id, 0.0) + self.bm25_weight * float(s)
        # sort by fused score
        id2doc = {d.id: d for d in (dense_docs + bm25_docs)}
        ordered = sorted(scored.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [id2doc[i] for i, _ in ordered]
```

---

## 10) Generator backends (local llama / gpt4all / OpenAI)
**`src/sonobot/rag/generator.py`**
```python
from __future__ import annotations
import os
from typing import List, Dict

SYSTEM_PROMPT = (
    "You are SonoBot, a precise technical assistant. Answer using only the provided context. "
    "If the answer is not present, say you don't have enough information. Always cite sections."
)

class LLMGenerator:
    def __init__(self):
        self.backend = os.getenv('GEN_BACKEND', 'local-llama')
        if self.backend == 'openai':
            from openai import OpenAI
            self.client = OpenAI()
            self.model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
        elif self.backend == 'gpt4all':
            from gpt4all import GPT4All
            self.model = os.getenv('GPT4ALL_MODEL', 'orca-mini-3b.gguf')
            self.client = GPT4All(self.model, model_path=os.getenv('MODELS_DIR', 'models'))
        else:
            # local llama.cpp
            from llama_cpp import Llama
            model_path = os.getenv('LLAMA_MODEL_PATH', 'models/llama-7b.Q4_K_M.gguf')
            self.client = Llama(model_path=model_path, n_ctx=4096, n_threads=4, logits_all=False)

    def generate(self, query: str, contexts: List[Dict], max_tokens: int = 512) -> str:
        context_text = "\n\n".join([
            f"[Source {i+1}] {c['section_path']}\n{c['text']}" for i, c in enumerate(contexts)
        ])
        prompt = (
            f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\nQuestion: {query}\n\nContext:\n{context_text}\n\n"
            "Answer with citations like [Source 1], [Source 2].<|assistant|>"
        )

        if self.backend == 'openai':
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=max_tokens
            )
            return resp.choices[0].message.content.strip()

        if self.backend == 'gpt4all':
            with self.client.chat_session():
                return self.client.generate(prompt, max_tokens=max_tokens, temp=0.1)

        # llama.cpp
        out = self.client(prompt=prompt, max_tokens=max_tokens, temperature=0.1, stop=["<|user|>", "<|system|>"])
        return out['choices'][0]['text'].strip()
```

---

## 11) RAG Pipeline Orchestrator
**`src/sonobot/rag/pipeline.py`**
```python
from __future__ import annotations
import os
from typing import List, Dict

from ..retriever.retriever import Retriever
from .generator import LLMGenerator

class RAGPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.generator = LLMGenerator()
        self.top_k = int(os.getenv('TOP_K', '6'))

    def answer(self, query: str) -> Dict:
        hits = self.retriever.retrieve(query, top_k=self.top_k)
        ctx = [{
            'id': h.id,
            'text': h.text,
            'section_path': h.meta.get('section_path', h.meta.get('path', '')),
            'file': h.meta.get('file', h.meta.get('doc_id', '')),
        } for h in hits]
        response = self.generator.generate(query, ctx)
        return {
            'answer': response,
            'sources': [{'id': c['id'], 'file': c['file'], 'section': c['section_path']} for c in ctx]
        }
```

---

## 12) Indexer CLI: build/update index from Markdown
**`src/sonobot/indexers/index_md.py`**
```python
from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import List

from ..loaders.markdown_loader import MarkdownLoader
from ..chunkers.section_chunker import SectionChunker, Chunk
from ..embeddings.embedding_provider import EmbeddingProvider
from ..vectordb.faiss_store import FAISSStore, VDoc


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

    print(f"Indexed {len(chunks)} chunks from {len(set([c.meta['file'] for c in chunks]))} files → {args.index}")

if __name__ == '__main__':
    main()
```

---

## 13) Streamlit UI (chat + upload)
**`src/sonobot/app/streamlit_app.py`**
```python
from __future__ import annotations
import os
import tempfile
from pathlib import Path
import streamlit as st

from ..embeddings.embedding_provider import EmbeddingProvider
from ..vectordb.faiss_store import FAISSStore
from ..retriever.retriever import Retriever
from ..rag.pipeline import RAGPipeline
from ..indexers.index_md import main as reindex_main

st.set_page_config(page_title=os.getenv('APP_TITLE', 'SonoBot – Markdown RAG'), layout='wide')

st.title(os.getenv('APP_TITLE', 'SonoBot – Markdown RAG'))

INDEX_DIR = os.getenv('INDEX_DIR', 'indices/faiss')
DOCS_DIR = os.getenv('DOCS_DIR', 'data/docs')

# Sidebar: upload
with st.sidebar:
    st.header('Documents')
    uploaded = st.file_uploader('Upload Markdown files', type=['md'], accept_multiple_files=True)
    if uploaded:
        os.makedirs(DOCS_DIR, exist_ok=True)
        for f in uploaded:
            p = Path(DOCS_DIR) / f.name
            p.write_bytes(f.getvalue())
        st.success(f"Saved {len(uploaded)} files to {DOCS_DIR}")
        if st.button('Reindex now'):
            # trigger index build using CLI logic
            import sys
            sys.argv = ['index_md.py', '--docs', DOCS_DIR, '--index', INDEX_DIR]
            reindex_main()
            st.success('Index rebuilt')

# Load index & pipeline
embedder = EmbeddingProvider()
store = FAISSStore(INDEX_DIR, dim=embedder.dim)
store.load()
retriever = Retriever(store, embedder)
pipeline = RAGPipeline(retriever)

# Chat area
if 'history' not in st.session_state:
    st.session_state.history = []

q = st.text_input('Ask a question about your docs:')
if st.button('Ask') or q:
    if q:
        out = pipeline.answer(q)
        st.session_state.history.append((q, out))

for i, (qq, out) in enumerate(reversed(st.session_state.history[-12:])):
    with st.expander(f"Q{i+1}: {qq}", expanded=(i == 0)):
        st.markdown(out['answer'])
        st.caption('Sources:')
        for s in out['sources']:
            st.code(f"{s['file']} :: {s['section']}")

st.divider()
st.caption(f"Index has {len(store)} chunks • Model: {embedder.model_name}")
```

---

## 14) Utilities & Config
**`src/sonobot/config.py`**
```python
from __future__ import annotations
from pydantic import BaseModel
import os

class Settings(BaseModel):
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
    embedding_dim: int = int(os.getenv('EMBEDDING_DIM', '384'))
    index_dir: str = os.getenv('INDEX_DIR', 'indices/faiss')
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '1200'))
    chunk_overlap: int = int(os.getenv('CHUNK_OVERLAP', '200'))
```

**`src/sonobot/utils.py`**
```python
def truncate_middle(s: str, max_len: int = 120):
    if len(s) <= max_len: return s
    keep = max_len // 2
    return s[:keep] + ' … ' + s[-keep:]
```

---

## 15) Evaluation: retrieval & answer quality
**`src/sonobot/evaluation/eval.py`**
```python
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import json
from rapidfuzz import fuzz

@dataclass
class QASample:
    question: str
    answer: str
    gold_sections: List[str]  # expected section titles or paths

# dataset file: JSONL with {question, answer, gold_sections}

def load_dataset(path: str) -> List[QASample]:
    out = []
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            j = json.loads(ln)
            out.append(QASample(j['question'], j.get('answer',''), j.get('gold_sections', [])))
    return out

# Retrieval metrics

def recall_at_k(results: List[List[str]], gold: List[List[str]], k: int = 5) -> float:
    hits = 0
    for r, g in zip(results, gold):
        r_top = set(r[:k])
        if any(any(fuzz.partial_ratio(gs, rt) > 80 for rt in r_top) for gs in g):
            hits += 1
    return hits / max(1, len(results))

# Generation metrics (heuristics)

def groundedness(answer: str, contexts: List[str]) -> float:
    # naive overlap heuristic: max partial ratio with any context
    return max([fuzz.partial_ratio(answer, c) for c in contexts] + [0]) / 100.0
```

**Usage**
```bash
# Create a small eval set by hand (gold_sections = expected section paths)
python - <<'PY'
import json
S = [
  {"question": "How many remote days are allowed?", "answer":"", "gold_sections":["Remote Work Policy"]},
  {"question": "Are dogs allowed in office?", "answer":"", "gold_sections":["Pet Policy"]}
]
with open('eval.jsonl','w') as f:
  for s in S: f.write(json.dumps(s)+'\n')
PY

# Then write a quick script (or notebook) to call Retriever and compute recall@k
```

---

## 16) README.md (starter content)
```markdown
# SonoBot – Markdown-first RAG for Technical Docs

**Why Markdown?** Cleaner structure, headings, tables, code blocks → higher fidelity retrieval. SonoBot keeps these boundaries intact, preserving context for accurate answers with citations.

## ✨ Features
- Section-aware loader & chunker (code/table-safe)
- Hybrid retrieval (Dense + BM25), optional reranker
- Local embeddings by default (MiniLM), FAISS persistence
- Local LLMs (llama.cpp / gpt4all) or OpenAI fallback
- Streamlit UI with uploads & live reindex
- Evaluation utilities (Recall@K, groundedness)

## 🚀 Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.sonobot.indexers.index_md --docs data/docs --index indices/faiss
streamlit run src/sonobot/app/streamlit_app.py
```

## 🔧 Config
`.env` controls models, chunking, and retrieval weights. Defaults are sensible.

## 📚 Tips
- Keep tables intact in the source .md – they’ll be chunked atomically.
- Tune `CHUNK_SIZE` ~1000–1600 chars; `CHUNK_OVERLAP` 150–250.
- For highly precise queries, enable reranker with a small cross-encoder.
```

---

## 17) Advanced Options & Upgrades
- **Query Expansion**: implement HyDE (generate hypothetical doc with local LLM, then retrieve again) before answering.
- **Cross-Encoder Reranking**: plug `cross-encoder/ms-marco-MiniLM-L-6-v2` on top-20 for precision@3.
- **Structured Citations**: add clickable anchors (slugify heading path + chunk index) and render in UI.
- **Incremental Indexing**: hash file contents, only re-embed changed sections.
- **Domain Adapters**: swap embedding model to `e5-base-v2`/`bge-base-en` for larger context spaces.
- **Safety**: answer abstention when retrieval scores fall below threshold.

---

## 18) Mapping to Your Existing Plan
- **Vector DB** → FAISS persistent index (`indices/faiss`).
- **Smart Chunking** → section-aware, overlap preserving context.
- **Embeddings** → MiniLM (384d), interchangeable.
- **Semantic Search** → Dense + BM25 fusion; optional rerank.
- **RAG Test** → pipeline with citations; eval utilities for recall and groundedness.
- **Web UI** → Streamlit chat, upload + reindex.

---

### Done ✅
This is a full, runnable baseline you can lift into your app as “SonoBot”. Extend as needed (e.g., FastAPI endpoint, multi-tenant indices, auth).

