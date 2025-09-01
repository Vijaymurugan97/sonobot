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

def create_sample_eval_dataset(output_path: str = 'eval.jsonl'):
    """Create a small evaluation dataset for testing."""
    samples = [
        {"question": "How many remote days are allowed?", "answer":"", "gold_sections":["Remote Work Policy"]},
        {"question": "Are dogs allowed in office?", "answer":"", "gold_sections":["Pet Policy"]},
        {"question": "What is the vacation policy?", "answer":"", "gold_sections":["Time Off", "Vacation Policy"]},
        {"question": "How do I submit expenses?", "answer":"", "gold_sections":["Expense Reporting", "Finance"]}
    ]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    
    print(f"Created sample evaluation dataset: {output_path}")

if __name__ == '__main__':
    create_sample_eval_dataset()
