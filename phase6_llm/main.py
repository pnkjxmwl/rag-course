# Set your API key first:
import os
import sys

os.environ["OPENAI_API_KEY"] = "sk-proj--"  # ← paste your real key
os.environ["HUGGINGFACE_API_KEY"] = "...."

sys.path.append("../phase5_prompts")

from prompt_builder import PromptBuilder, RAGPrompt
from llm_client import HuggingFaceLLMClient


builder = PromptBuilder(domain="DevOps")
client = HuggingFaceLLMClient()


context = """
--- Context 1 ---
[Source: runbook.txt]
OOMKilled means the container exceeded its memory limit.
To fix: increase memory limits in the deployment spec.
Run kubectl top pod to see usage.
"""

prompt = builder.build("What is OOMKilled and how do I fix it?", context)
response = client.generate(prompt.to_messages())

print(f"Answer:{response.content}")
print(f"Tokens used:{response.total_tokens}")
print(f"Latency:{response.latency_ms}ms")