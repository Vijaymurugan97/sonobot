from __future__ import annotations
import os
from typing import List, Dict
import platform

SYSTEM_PROMPT = (
    "You are SonoBot, a precise technical assistant. Answer using only the provided context. "
    "If the answer is not present, say you don't have enough information. Always cite sections."
)

class LLMGenerator:
    def __init__(self):
        # Default backend: prefer gpt4all on Windows for easier setup
        default_backend = 'gpt4all' if platform.system() == 'Windows' else 'local-llama'
        self.backend = os.getenv('GEN_BACKEND', default_backend)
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
            except ImportError:
                raise ImportError("GPT4All package not installed. Run: pip install gpt4all")
            # Require local GGUF without auto-download
            models_dir = os.getenv('MODELS_DIR', 'models')
            self.model = os.getenv('GPT4ALL_MODEL', 'orca-mini-3b.gguf')
            gguf_path = os.path.join(models_dir, self.model)
            if not os.path.exists(gguf_path):
                raise FileNotFoundError(
                    "GPT4All model missing: "
                    f"{gguf_path}. Download one via: \n"
                    "  python scripts/setup_llm.py --preset orca-mini-3b\n"
                    "or set MODELS_DIR/GPT4ALL_MODEL to an existing .gguf file."
                )
            # Prevent network download attempts
            self.client = GPT4All(self.model, model_path=models_dir, allow_download=False)
        else:
            # local llama.cpp
            try:
                from llama_cpp import Llama
            except ImportError:
                raise ImportError("llama-cpp-python package not installed. Run: pip install llama-cpp-python")
            model_path = os.getenv('LLAMA_MODEL_PATH', 'models/llama-7b.Q4_K_M.gguf')
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    "Llama.cpp model missing: "
                    f"{model_path}. Download one via: \n"
                    "  python scripts/setup_llm.py --preset tinyllama-1.1b-chat-q4_k_m --backend local-llama\n"
                    "or set LLAMA_MODEL_PATH to an existing .gguf file."
                )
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
