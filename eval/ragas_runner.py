import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from eval.tracer import get_unscored_traces, update_trace_scores

load_dotenv()


def get_ragas_llm():
    """
    Use Groq as the judge LLM for RAGAS.
    Same free API key we already have.
    """
    return LangchainLLMWrapper(
        ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    )


def get_ragas_embeddings():
    """
    Use our local sentence-transformers model for embeddings.
    No API cost.
    """
    return LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    )


def score_traces() -> list[dict]:
    """
    Fetch all unscored traces, run RAGAS on them,
    and save scores back into traces.json.
    Returns list of scored traces.
    """
    traces = get_unscored_traces()

    if not traces:
        print("No unscored traces found.")
        return []

    print(f"Scoring {len(traces)} unscored trace(s) with RAGAS...")

    llm        = get_ragas_llm()
    embeddings = get_ragas_embeddings()

    scored = []

    for trace in traces:
        print(f"\nScoring: {trace['id']}")
        print(f"  Question: {trace['question'][:60]}...")

        try:
            # RAGAS expects a HuggingFace Dataset format
            data = {
                "question":  [trace["question"]],
                "answer":    [trace["answer"]],
                "contexts":  [trace["contexts"]],  # list of lists
            }
            dataset = Dataset.from_dict(data)

            # Run evaluation
            result = evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy],
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=False,
            )

            scores = {
                "faithfulness":     round(float(result["faithfulness"]), 3),
                "answer_relevancy": round(float(result["answer_relevancy"]), 3),
            }

            print(f"  faithfulness     : {scores['faithfulness']}")
            print(f"  answer_relevancy : {scores['answer_relevancy']}")

            # Save scores back into traces.json
            update_trace_scores(trace["id"], scores)
            trace["ragas_scores"] = scores
            scored.append(trace)

        except Exception as e:
            print(f"  ❌ Failed to score {trace['id']}: {e}")
            continue

    print(f"\nDone. Scored {len(scored)}/{len(traces)} traces.")
    return scored


# ── Run directly ─────────────────────────────────────────
if __name__ == "__main__":
    scored = score_traces()

    if scored:
        print("\n=== Summary ===")
        for t in scored:
            s = t["ragas_scores"]
            print(f"  Q: {t['question'][:50]}")
            print(f"     faithfulness     : {s['faithfulness']}")
            print(f"     answer_relevancy : {s['answer_relevancy']}")