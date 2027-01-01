"""Run the ontology competency questions and print real SPARQL answers.

Run:  python scripts/competency_questions.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from chatbot.ontology import Ontology


def main() -> int:
    ontology = Ontology(config.ONTOLOGY_PATH)
    print("Ontology stats:", ontology.stats())
    for item in ontology.competency_questions():
        print("\n" + item["question"])
        for answer in item["answers"]:
            print("  -", answer)
        if not item["answers"]:
            print("  (no answers — check the ontology)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
