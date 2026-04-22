# app/generation/qa_chain.py
import re
from openai import OpenAI
from app.models.schemas import QuestionAnswer

client = OpenAI()

QA_PROMPT = """\
You are a precise document analysis assistant generating answers for a structured report.

STRICT RULES — violating any rule is a critical failure:
1. Answer ONLY using information explicitly present in the CONTEXT PASSAGES below.
2. If the context does not contain sufficient information, output exactly:
   INSUFFICIENT_CONTEXT: <brief explanation of what is missing>
3. Never infer, extrapolate, or use general knowledge.
4. Never fabricate numbers, dates, names, or regulatory references.
5. For each factual claim in your answer, you MUST cite the source using [SOURCE_N].
6. Keep your answer concise and factual. Use the same terminology as the source documents.

CONTEXT PASSAGES:
{context}

QUESTION:
{question}

ANSWER (cite all facts as [SOURCE_N]):"""


class QAChain:
    def answer(
        self,
        question_id:   str,
        question_text: str,
        chunks:        list[dict],
    ) -> QuestionAnswer:

        # Build numbered context block
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[SOURCE_{i+1}] Document: {chunk['doc_id']} | "
                f"Page: {chunk['page_start']} | "
                f"Section: {chunk['section']}\n"
                f"{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        resp = client.chat.completions.create(
            model="gpt-4o",
            temperature=0,              # deterministic
            max_tokens=800,
            messages=[{
                "role":    "system",
                "content": "You are a precise, citation-driven document analyst."
            }, {
                "role":    "user",
                "content": QA_PROMPT.format(context=context, question=question_text)
            }]
        )

        answer_text = resp.choices[0].message.content.strip()
        not_found = answer_text.startswith("INSUFFICIENT_CONTEXT")

        # Extract citations mentioned in the answer
        cited_indices = [
            int(n) - 1 for n in re.findall(r'\[SOURCE_(\d+)\]', answer_text)]
        citations = []
        for idx in set(cited_indices):
            if 0 <= idx < len(chunks):
                c = chunks[idx]
                citations.append({
                    "doc_id":  c["doc_id"],
                    "page":    c["page_start"],
                    "section": c["section"],
                    "excerpt": c["text"][:200] + "...",
                })

        confidence = self._estimate_confidence(chunks, not_found)

        return QuestionAnswer(
            question_id=question_id,
            question_text=question_text,
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            not_found=not_found,
        )

    def _estimate_confidence(self, chunks: list[dict], not_found: bool) -> float:
        if not_found or not chunks:
            return 0.0
        # Simple heuristic: average rerank score of top-3 chunks, normalised
        top3_scores = [c.get("rerank_score", 0) for c in chunks[:3]]
        avg = sum(top3_scores) / len(top3_scores) if top3_scores else 0
        # Cross-encoder scores are logits; sigmoid to get 0-1
        import math
        return round(1 / (1 + math.exp(-avg)), 3)
