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
