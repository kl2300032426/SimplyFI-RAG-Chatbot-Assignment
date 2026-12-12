"""Small retrieval smoke/evaluation runner using the bundled sample dataset."""

from pathlib import Path

from rag import DatasetRAG, FALLBACK_ANSWER, load_documents


SAMPLE_QUESTIONS = [
    ("When is the fall application deadline?", "R001"),
    ("How much does undergraduate tuition cost?", "R006"),
    ("Where is the library?", "R012"),
    ("When can I move into the residence halls?", "R016"),
    ("How can I contact campus IT?", "R013"),
    ("Is there a tuition payment plan?", "R010"),
    ("When is the spring application deadline?", "R002"),
    ("What documents are needed for transfer admission?", "R005"),
]

OUT_OF_DATASET_QUESTIONS = [
    "What is the college football team's record?",
    "What will the weather be next Tuesday?",
]


def main() -> None:
    data_path = Path(__file__).parent / "data" / "college_faq.csv"
    rag = DatasetRAG(load_documents(data_path.read_bytes(), data_path.name))

    in_dataset_passed = 0
    print("In-dataset retrieval tests")
    for question, expected_id in SAMPLE_QUESTIONS:
        matches = rag.retrieve(question, top_k=3)
        actual_ids = [match.document.source_id for match in matches]
        passed = expected_id in actual_ids
        in_dataset_passed += passed
        print(
            f"{'PASS' if passed else 'FAIL'} | {question} | "
            f"expected {expected_id}, retrieved {actual_ids}"
        )

    out_of_dataset_passed = 0
    print("\nOut-of-dataset refusal tests")
    for question in OUT_OF_DATASET_QUESTIONS:
        matches = rag.retrieve(question, top_k=3)
        passed = not matches
        out_of_dataset_passed += passed
        print(
            f"{'PASS' if passed else 'FAIL'} | {question} | "
            f"{FALLBACK_ANSWER if passed else [m.document.source_id for m in matches]}"
        )

    total = len(SAMPLE_QUESTIONS) + len(OUT_OF_DATASET_QUESTIONS)
    passed = in_dataset_passed + out_of_dataset_passed
    print(f"\nResult: {passed}/{total} retrieval/grounding checks passed.")


if __name__ == "__main__":
    main()
