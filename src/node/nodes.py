"""LangGraph nodes for the Agentic RAG workflow.

The 'agentic' behaviour lives in the graph structure itself:
  retrieve_docs → grade_docs → (relevant) → generate_answer
                             → (not relevant) → rewrite_and_retrieve → generate_answer

generate_answer does a single, direct LLM call with the already-graded
context.  No tool-calling loop is needed — the graph handles all routing.
"""

from typing import List

from langchain_core.documents import Document
from src.state.rag_state import RAGState


class RAGNodes:
    """Node functions for the LangGraph RAG workflow."""

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    # ── Node 1: retrieve ──────────────────────────────────────────────────────
    def retrieve_docs(self, state: RAGState) -> RAGState:
        """FAISS semantic search over the indexed corpus."""
        docs = self.retriever.invoke(state.question)
        return RAGState(question=state.question, retrieved_docs=docs)

    # ── Node 2: grade ─────────────────────────────────────────────────────────
    def grade_docs(self, state: RAGState) -> RAGState:
        """
        LLM relevance check.  Returns grade='relevant' or 'not_relevant'.
        Short-circuits to 'not_relevant' when no docs were retrieved so no
        LLM call is wasted.
        """
        if not state.retrieved_docs:
            return RAGState(
                question=state.question,
                retrieved_docs=[],
                grade="not_relevant",
            )

        context_preview = "\n\n".join(
            doc.page_content[:300] for doc in state.retrieved_docs[:3]
        )
        prompt = (
            f"Question: {state.question}\n\n"
            f"Retrieved passages:\n{context_preview}\n\n"
            "Do the passages contain information useful for answering the question?\n"
            "Reply with exactly one word: 'relevant' or 'not relevant'."
        )
        raw = self.llm.invoke(prompt).content.strip().lower()
        grade = "not_relevant" if "not" in raw else "relevant"

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            grade=grade,
        )

    # ── Node 3: rewrite + retry ───────────────────────────────────────────────
    def rewrite_and_retrieve(self, state: RAGState) -> RAGState:
        """
        Called once when grade_docs returns 'not_relevant'.
        Rewrites the query, re-fetches docs, then hard-sets grade='relevant'
        so the graph always continues to generate_answer (max 1 retry, no loop).
        """
        rewrite_prompt = (
            f"The query below failed to retrieve relevant documents:\n{state.question}\n\n"
            "Rewrite it as a clearer, more specific search query. "
            "Return only the rewritten query, nothing else."
        )
        rewritten = self.llm.invoke(rewrite_prompt).content.strip()
        docs = self.retriever.invoke(rewritten)

        return RAGState(
            question=state.question,
            retrieved_docs=docs,
            grade="relevant",
        )

    # ── Node 4: answer ────────────────────────────────────────────────────────
    def generate_answer(self, state: RAGState) -> RAGState:
        """
        Synthesise a final answer from the graded retrieved passages.

        Uses a single direct LLM call — no tool-calling loop.  All the
        agentic routing (retrieval, grading, query rewriting) has already
        been handled by the upstream graph nodes, so by this point
        state.retrieved_docs contains the best available context.
        """
        if state.retrieved_docs:
            context = "\n\n".join(
                f"[{i}] {doc.page_content}"
                for i, doc in enumerate(state.retrieved_docs, 1)
            )
            prompt = (
                "You are a helpful assistant. Answer the question using only "
                "the provided context. Be concise and accurate.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {state.question}\n\n"
                "Answer:"
            )
        else:
            prompt = (
                "You are a helpful assistant. Answer the following question "
                "as best you can.\n\n"
                f"Question: {state.question}\n\nAnswer:"
            )

        response = self.llm.invoke(prompt)
        answer = getattr(response, "content", str(response)).strip()

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=answer or "Could not generate an answer.",
        )
