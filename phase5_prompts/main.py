from prompt_builder import PromptBuilder

builder = PromptBuilder(domain="DevOps")
context = """
--- Context 1 (relevance: 0.85) ---
[Source: runbook.txt]
OOMKilled means the container exceeded its memory limit and was killed by the kernel.
"""

prompt = builder.build(
    question="What does OOMKilled mean and how do I fix it?",
    context=context
)

print("SYSTEM:")
print(prompt.system_message)
print("\nUSER:")
print(prompt.user_message)
print(f"\nEstimated tokens:{builder.estimate_tokens(prompt)}")