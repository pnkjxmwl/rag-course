"""
Prompt Builder — Phase 5
WHY: The prompt is the interface between retrieval and generation.
A well-designed prompt dramatically reduces hallucination
and improves answer quality. This deserves its own module.
"""

from typing import List, Optional
from dataclasses import dataclass


@dataclass
class RAGPrompt:
    """Structured representation of a complete RAG prompt."""
    system_message: str
    user_message: str

    def to_messages(self) -> List[dict]:
        """Convert to OpenAI messages format."""
        return [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": self.user_message},
        ]


class PromptBuilder:
    """
    Builds structured, grounded prompts for RAG.

    Design principle: Prompts are code. Treat them with the same
    care as your production code — version them, test them, iterate.
    """

    # System message: defines the AI's persona, capabilities, constraints
    # WHY this design?
    # - "ONLY use the provided context" → prevents hallucination
    # - "If the answer is not in the context" → graceful failure
    # - "Cite the source" → traceability (critical for production)
    SYSTEM_TEMPLATE = """You are an expert{domain} assistant with deep technical knowledge.

Your job is to answer questions accurately and concisely based on the provided context.

STRICT RULES:
1. Answer ONLY using information from the provided context.
2. If the answer is not in the context, say: "I don't have enough information to answer this based on the provided documents."
3. Cite your sources when possible (e.g., "According to [Source: runbook.pdf]...").
4. Do not make assumptions or add information not present in the context.
5. If the context is partially relevant, answer what you can and note the limitations.
6. Be concise but complete. Prefer bullet points for multi-step answers.
"""

    USER_TEMPLATE = """Based on the following context, answer the question below.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Question:{question}

Answer:"""

    def __init__(self, domain: str = "technical"):
        """
        domain: The domain of the assistant (e.g., "DevOps", "legal", "medical").
        This helps the LLM adopt the right expertise tone.
        """
        self.domain = domain

    def build(
        self,
        question: str,
        context: str,
        include_citations: bool = True,
    ) -> RAGPrompt:
        """
        Build a complete RAG prompt from a question and retrieved context.

        Args:
            question: The user's question
            context: Retrieved and formatted context chunks
            include_citations: Whether to ask for source citations

        Returns:
            RAGPrompt ready to send to an LLM
        """
        system = self.SYSTEM_TEMPLATE.format(domain=self.domain)

        user = self.USER_TEMPLATE.format(
            context=context,
            question=question,
        )

        return RAGPrompt(system_message=system, user_message=user)

    def build_with_history(
        self,
        question: str,
        context: str,
        conversation_history: List[dict],
    ) -> List[dict]:
        """
        Build a multi-turn conversation prompt.
        WHY: Production RAG systems often need conversation memory.
        Users ask follow-up questions like "What about the second point?"
        """
        base_prompt = self.build(question, context)
        messages = base_prompt.to_messages()

        # Insert history before the current question
        # Format: [system, ...history..., current_user_msg]
        return [messages[0]] + conversation_history + [messages[1]]

    def estimate_tokens(self, prompt: RAGPrompt) -> int:
        """
        Rough token estimate for the full prompt.
        WHY: LLMs have context windows. You need to ensure
        system + context + question + expected answer < max_tokens.
        Rule of thumb: 1 token ≈ 4 characters.
        """
        total_chars = (
            len(prompt.system_message) +
            len(prompt.user_message)
        )
        return total_chars // 4  # Rough estimate