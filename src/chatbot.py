import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC


@dataclass
class RetrievedChunk:
    title: str
    content: str
    source: str
    score: float


class SmartCampusChatbot:
    def __init__(self, intents_path: str, knowledge_path: str) -> None:
        self.intents_path = Path(intents_path)
        self.knowledge_path = Path(knowledge_path)
        self.intent_model = LinearSVC()
        self.intent_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.kb_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.intent_to_responses: Dict[str, List[str]] = {}
        self.kb_docs: List[Dict[str, str]] = []
        self.kb_matrix = None

        self._load_and_train()

    def _load_and_train(self) -> None:
        with self.intents_path.open("r", encoding="utf-8") as f:
            intents_data = json.load(f)["intents"]

        patterns: List[str] = []
        labels: List[str] = []

        for item in intents_data:
            tag = item["tag"]
            self.intent_to_responses[tag] = item["responses"]
            for pattern in item["patterns"]:
                patterns.append(pattern)
                labels.append(tag)

        x_intent = self.intent_vectorizer.fit_transform(patterns)
        self.intent_model.fit(x_intent, labels)

        with self.knowledge_path.open("r", encoding="utf-8") as f:
            self.kb_docs = json.load(f)

        kb_texts = [f"{doc['title']} {doc['content']}" for doc in self.kb_docs]
        self.kb_matrix = self.kb_vectorizer.fit_transform(kb_texts)

    def detect_intent(self, text: str) -> str:
        vec = self.intent_vectorizer.transform([text])
        return str(self.intent_model.predict(vec)[0])

    def retrieve(self, query: str, top_k: int = 2) -> List[RetrievedChunk]:
        query_vec = self.kb_vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.kb_matrix)[0]
        top_idx = scores.argsort()[::-1][:top_k]

        results: List[RetrievedChunk] = []
        for idx in top_idx:
            doc = self.kb_docs[idx]
            results.append(
                RetrievedChunk(
                    title=doc["title"],
                    content=doc["content"],
                    source=doc["source"],
                    score=float(scores[idx]),
                )
            )
        return results

    def generate_response(self, user_query: str) -> str:
        intent = self.detect_intent(user_query)
        base_response = random.choice(self.intent_to_responses.get(intent, ["Maaf, saya belum memahami pertanyaan Anda."]))
        retrieved = self.retrieve(user_query, top_k=2)

        context_lines = [
            f"- {item.title}: {item.content} (Sumber: {item.source}, skor={item.score:.2f})"
            for item in retrieved
            if item.score > 0.05
        ]

        if not context_lines:
            return base_response

        return (
            f"{base_response}\n\n"
            "Berikut informasi relevan yang saya temukan:\n"
            + "\n".join(context_lines)
        )
