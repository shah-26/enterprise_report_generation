# app/reporting/template_filler.py
from jinja2 import Environment, FileSystemLoader, StrictUndefined
import json

TABLE_TO_TEXT_PROMPT = """\
Convert the following markdown table into a clear, concise prose paragraph.
- Preserve all numeric values exactly as they appear
- Mention column headers as context
- Do not add any interpretation or analysis
- If the table contains safety or regulatory data, flag it with [REGULATORY DATA]

Table:
{table_markdown}

Prose summary:"""


class TemplateFiller:
    """
    Template uses Jinja2 syntax:
      {{ answers["Q1.1"].answer }}
      {{ answers["Q1.1"].citations[0].page }}
      {% if answers["Q1.1"].not_found %}[DATA NOT FOUND]{% endif %}
    """

    def __init__(self, template_dir: str = "templates/"):
        self.env = Environment(
            loader=FileSystemLoader(template_dir),
            undefined=StrictUndefined,   # Raise on any missing variable — no silent gaps
        )

    def fill(
        self,
        template_name: str,
        answers: dict[str, "QuestionAnswer"],
        metadata: dict,
    ) -> str:
        tmpl = self.env.get_template(template_name)
        return tmpl.render(
            answers={qa.question_id: qa for qa in answers.values()},
            metadata=metadata,
        )
