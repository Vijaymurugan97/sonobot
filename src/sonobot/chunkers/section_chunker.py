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
        chunks: List[str] = []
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
