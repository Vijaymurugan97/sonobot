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
            try:
                from openai import OpenAI
                self.client = OpenAI()
                self.model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
            except ImportError:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
        elif self.backend == 'gpt4all':
            try:
                from gpt4all import GPT4All
                self.model = os.getenv('GPT4ALL_MODEL', 'orca-mini-3b.gguf')
                self.client = GPT4All(self.model, model_path=os.getenv('MODELS_DIR', 'models'))
            except ImportError:
                raise ImportError("GPT4All package not installed. Run: pip install gpt4all")
        else:
            # local llama.cpp
            try:
                from llama_cpp import Llama
                model_path = os.getenv('LLAMA_MODEL_PATH', 'models/llama-7b.Q4_K_M.gguf')
                self.client = Llama(model_path=model_path, n_ctx=4096, n_threads=4, logits_all=False)
            except ImportError:
                raise ImportError("llama-cpp-python package not installed. Run: pip install llama-cpp-python")

    def generate(self, query: str, contexts: List[Dict], max_tokens: int = 512) -> str:
        context_text = "\n\n".join([
            f"[Source {i+1}] {c['section_path']}\n{c['text']}" for i, c in enumerate(contexts)
        ])
        prompt = (
            f"<|system|>\n{SYSTEM_PROMPT}\n<|user|>\nQuestion: {query}\n\nContext:\n{context_text}\n\n"
            "Answer with citations like [Source 1], [Source 2].<|assistant|>"
        )

        if self.backend == 'openai':
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": f"Question: {query}\n\nContext:\n{context_text}\n\nAnswer with citations like [Source 1], [Source 2]."}],
                    temperature=0.1,
                    max_tokens=max_tokens
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                return f"Error generating response with OpenAI: {str(e)}"

        if self.backend == 'gpt4all':
            try:
                with self.client.chat_session():
                    return self.client.generate(prompt, max_tokens=max_tokens, temp=0.1)
            except Exception as e:
                return f"Error generating response with GPT4All: {str(e)}"

        # llama.cpp
        try:
            out = self.client(prompt=prompt, max_tokens=max_tokens, temperature=0.1, stop=["<|user|>", "<|system|>"])
            return out['choices'][0]['text'].strip()
        except Exception as e:
            return f"Error generating response with Llama.cpp: {str(e)}"
