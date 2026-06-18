"""
LLM Client — Phase 6
WHY: Abstracts the LLM API call behind a clean interface.
This lets you swap LLM providers (OpenAI → Anthropic → local)
without changing the RAG pipeline code.
"""

import os
import time
import requests
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Structured LLM response with usage tracking."""
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class OpenAILLMClient:
    """
    Wrapper around OpenAI's chat completion API.

    WHY wrap it?
    - Adds retry logic (API calls fail ~1-2% of the time)
    - Adds latency tracking (critical for production SLAs)
    - Adds token usage logging (for cost monitoring)
    - Makes testing easier (mock this class in unit tests)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",   # Fast, cheap, good enough for RAG
        temperature: float = 0.1,      # Low = more factual, less creative
        max_tokens: int = 1000,
        max_retries: int = 3,
    ):
        """
        temperature: Controls randomness.
        - 0.0 = completely deterministic (same input → same output)
        - 1.0 = creative and varied
        WHY 0.1 for RAG? We want factual, grounded answers, not creative ones.
        """
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    def generate(self, messages: List[dict]) -> LLMResponse:
        """
        Generate a response from the LLM.
        Includes retry logic for transient failures.
        """
        start_time = time.time()
        last_error = None

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )

                latency = (time.time() - start_time) * 1000

                return LLMResponse(
                    content=response.choices[0].message.content,
                    model=response.model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    latency_ms=round(latency, 2),
                )

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"LLM call failed (attempt{attempt+1}):{e}. "
                          f"Retrying in{wait_time}s...")
                    time.sleep(wait_time)

        raise RuntimeError(f"LLM call failed after{self.max_retries} attempts:{last_error}")


class LocalLLMClient:
    """
    Uses Ollama for free, local LLM inference.
    WHY Ollama for development:
    - No API costs
    - Works offline
    - Supports llama3, mistral, etc.

    Setup: Install Ollama, then: ollama pull llama3.2
    """

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def generate(self, messages: List[dict]) -> LLMResponse:
        import requests
        import json

        start_time = time.time()

        # Ollama's API format
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }

        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload
        )
        response.raise_for_status()
        data = response.json()

        latency = (time.time() - start_time) * 1000
        return LLMResponse(
            content=data["message"]["content"],
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            latency_ms=round(latency, 2),
        )
    
class HuggingFaceLLMClient:
    """
    Uses HuggingFace OpenAI-compatible Router API
    (BEST option for your setup)
    """

    def __init__(
        self,
        model: str = "zai-org/GLM-5.2:together",
        max_tokens: int = 500,
        temperature: float = 0.1,
    ):
        from openai import OpenAI

        self.client = OpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key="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",
        )


        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, messages: List[dict]) -> LLMResponse:
        start_time = time.time()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        latency = (time.time() - start_time) * 1000

        return LLMResponse(
            content=response.choices[0].message.content,
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            latency_ms=round(latency, 2),
        )