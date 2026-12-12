import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rag import (
    FALLBACK_ANSWER,
    DatasetRAG,
    Document,
    load_documents,
)


def test_load_documents_cleans_empty_and_duplicate_csv_rows():
    documents = load_documents(
        b"question,answer\nHow much is tuition?,12000\nHow much is tuition?,12000\n, \n",
        "faq.csv",
    )

    assert len(documents) == 1
    assert documents[0].source_id == "R001"
    assert "answer: 12000" in documents[0].content


def test_load_documents_accepts_json_record_lists():
    documents = load_documents(
        json.dumps({"records": [{"question": "Where?", "answer": "Library"}]}).encode(),
        "faq.json",
    )

    assert documents[0].fields == {"question": "Where?", "answer": "Library"}


def test_load_documents_rejects_unsupported_file_types():
    with pytest.raises(ValueError, match="CSV or JSON"):
        load_documents(b"data", "faq.txt")


def test_bundled_dataset_loads_all_rows_and_preserves_commas():
    dataset_path = Path(__file__).parents[1] / "data" / "college_faq.csv"
    documents = load_documents(dataset_path.read_bytes(), dataset_path.name)

    assert len(documents) == 20
    assert "$12,400 per semester" in documents[5].fields["answer"]


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            text = text.lower()
            vectors.append(
                [
                    1.0 if "tuition" in text or "cost" in text else 0.0,
                    1.0 if "library" in text or "books" in text else 0.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


class FakeGroq:
    def __init__(self, content):
        self.content = content
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def rag():
    documents = [
        Document("R001", "question: tuition cost | answer: $12,400 per semester", {}),
        Document("R002", "question: library books | answer: Harper Learning Commons", {}),
    ]
    return DatasetRAG(documents, embedder=FakeEmbedder(), similarity_threshold=0.3)


def test_retrieve_finds_paraphrased_question_and_orders_sources(rag):
    results = rag.retrieve("What is the cost of tuition?", top_k=2)

    assert results[0].document.source_id == "R001"
    assert results[0].score == pytest.approx(1.0)


def test_out_of_dataset_question_returns_exact_fallback_without_llm(rag):
    result = rag.answer("What is the weather tomorrow?")

    assert result.text == FALLBACK_ANSWER
    assert result.sources == []


def test_supported_answer_sends_only_retrieved_context_and_returns_sources(rag):
    client = FakeGroq(
        '{"supported": true, "answer": "Tuition is $12,400 per semester. [R001]"}'
    )

    result = rag.answer("What is the tuition cost?", groq_client=client)

    assert result.text == "Tuition is $12,400 per semester."
    assert [source.document.source_id for source in result.sources] == ["R001"]
    assert "R002" not in client.request["messages"][1]["content"]
    assert "do not mention record IDs" in client.request["messages"][0]["content"]


def test_model_unsupported_response_is_normalized_to_exact_fallback(rag):
    client = FakeGroq('{"supported": false, "answer": "I am not sure."}')

    result = rag.answer("What is the tuition cost?", groq_client=client)

    assert result.text == FALLBACK_ANSWER


def test_missing_groq_key_is_reported_for_a_supported_question(rag, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Groq API key"):
        rag.answer("What is the tuition cost?")
