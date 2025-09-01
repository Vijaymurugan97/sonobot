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
