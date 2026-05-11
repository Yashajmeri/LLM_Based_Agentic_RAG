"""Evaluation harness for the Agentic RAG system.

Runs 6 hardcoded question-answer pairs through the full LangGraph pipeline,
scores each answer via cosine similarity against the expected answer using a
local sentence-transformer, prints a per-question summary, and saves results
to eval_results.json.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.graph_builder.graph_builder import GraphBuilder
from src.vectorstore.vectorstore import VectorStore

# ---------------------------------------------------------------------------
# Evaluation pairs — grounded in the two default Lilian Weng posts:
#   • https://lilianweng.github.io/posts/2023-06-23-agent/   (LLM agents)
#   • https://lilianweng.github.io/posts/2024-04-12-diffusion-video/ (video)
# ---------------------------------------------------------------------------
EVAL_PAIRS = [
    {
        "question": "What are the three main components of an LLM-powered autonomous agent system?",
        "expected": (
            "The three main components are planning (task decomposition and self-reflection), "
            "memory (short-term in-context storage and long-term external storage), "
            "and tool use (external APIs, search engines, and code execution)."
        ),
    },
    {
        "question": "How does chain-of-thought prompting help LLM agents solve complex tasks?",
        "expected": (
            "Chain-of-thought prompting generates a sequence of intermediate reasoning steps "
            "before the final answer, allowing the model to decompose hard problems into "
            "smaller, more manageable sub-steps and arrive at more accurate conclusions."
        ),
    },
    {
        "question": "What types of memory storage does an LLM agent system use?",
        "expected": (
            "LLM agents have access to sensory memory for raw inputs, short-term in-context "
            "memory limited by the context window, and long-term external memory via vector "
            "databases that support fast fuzzy retrieval."
        ),
    },
    {
        "question": "What is the ReAct framework and how does it combine reasoning and acting?",
        "expected": (
            "ReAct prompts the model to interleave verbal reasoning traces with discrete "
            "actions, creating a thought-action-observation loop that allows dynamic planning, "
            "interaction with external tools, and updating of the reasoning process based on "
            "new observations."
        ),
    },
    {
        "question": "What are the key challenges of applying diffusion models to video generation?",
        "expected": (
            "The main challenges are maintaining temporal consistency across frames, handling "
            "the much larger data dimensionality of video compared to images, and the "
            "substantially higher computational cost of both training and inference."
        ),
    },
    {
        "question": "What is classifier-free guidance and what trade-off does it introduce in diffusion models?",
        "expected": (
            "Classifier-free guidance jointly trains a conditional and an unconditional "
            "diffusion model and at inference extrapolates the output in the direction of the "
            "conditional model, improving sample quality and prompt alignment at the cost of "
            "reduced diversity."
        ),
    },
]

EMBEDDER_MODEL = "all-MiniLM-L6-v2"
RESULTS_PATH = Path("eval_results.json")


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def init_rag() -> GraphBuilder:
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    vector_store = VectorStore()
    documents = doc_processor.process_urls(Config.DEFAULT_URLS)
    vector_store.create_vectorstore(documents)
    graph_builder = GraphBuilder(retriever=vector_store.get_retriever(), llm=llm)
    graph_builder.build()
    return graph_builder


def _bar(score: float, width: int = 20) -> str:
    filled = round(score * width)
    return "█" * filled + "░" * (width - filled)


def main() -> None:
    print("=" * 70)
    print("  Agentic RAG — Evaluation")
    print("=" * 70)

    print("\n[1/3] Initializing RAG system (loading docs + building index)...")
    rag = init_rag()

    print("[2/3] Loading sentence-transformer embedder...")
    embedder = SentenceTransformer(EMBEDDER_MODEL)

    print(f"[3/3] Running {len(EVAL_PAIRS)} evaluation questions\n")
    print("-" * 70)

    records = []
    scores = []

    for idx, pair in enumerate(EVAL_PAIRS, 1):
        question = pair["question"]
        expected = pair["expected"]

        print(f"Q{idx}: {question}")

        t0 = time.time()
        state = rag.run(question)
        elapsed = time.time() - t0

        actual = state.get("answer", "") or ""

        emb_exp, emb_act = embedder.encode([expected, actual])
        score = _cosine_sim(emb_exp, emb_act)
        scores.append(score)

        print(f"     Score : {score:.3f}  [{_bar(score)}]  ({elapsed:.1f}s)")
        preview = actual[:120] + ("..." if len(actual) > 120 else "")
        print(f"     Answer: {preview}")
        print()

        records.append(
            {
                "question": question,
                "expected_answer": expected,
                "actual_answer": actual,
                "cosine_similarity": round(score, 4),
                "response_time_s": round(elapsed, 2),
            }
        )

    avg = float(np.mean(scores))
    min_score = float(np.min(scores))
    max_score = float(np.max(scores))

    print("-" * 70)
    print(f"  Average score : {avg:.3f}  [{_bar(avg)}]")
    print(f"  Min / Max     : {min_score:.3f} / {max_score:.3f}")
    print("=" * 70)

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "llm_model": Config.LLM_MODEL,
        "embedder_model": EMBEDDER_MODEL,
        "num_questions": len(EVAL_PAIRS),
        "average_score": round(avg, 4),
        "min_score": round(min_score, 4),
        "max_score": round(max_score, 4),
        "results": records,
    }

    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nResults saved → {RESULTS_PATH.resolve()}")


if __name__ == "__main__":
    main()
