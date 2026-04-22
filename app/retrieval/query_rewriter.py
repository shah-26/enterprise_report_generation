# app/retrieval/query_rewriter.py
import json
from openai import OpenAI

client = OpenAI()

QUERY_REWRITE_PROMPT = """\
You are a search query optimisation assistant.

Given a question from a structured report questionnaire, generate EXACTLY 3 alternative
search queries that will help retrieve relevant passages from technical documents.

Rules:
- Each query must be independently useful (different angle, keywords, or phrasing)
- Preserve all domain-specific terms verbatim
- Do not add information not present in the original question
- Output ONLY a JSON array of 3 strings, no explanation

Original question: {question}

Output:"""


class QueryRewriter:
    def rewrite(self, question: str) -> list[str]:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[{
                "role": "user",
                "content": QUERY_REWRITE_PROMPT.format(question=question)
            }]
        )
        raw = resp.choices[0].message.content.strip()
        queries = json.loads(raw)
        # Always include the original
        return [question] + [q for q in queries if q != question]
