"""Core logic for a lightweight smart QA assistant."""

from __future__ import annotations

import ast
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


@dataclass
class KnowledgeItem:
    question: str
    answer: str
    source: str = "builtin"


class SmartQAEngine:
    """A simple retrieval-augmented QA engine with intent handling."""

    def __init__(self, knowledge_path: str | None = None) -> None:
        self.knowledge_items: list[KnowledgeItem] = self._default_knowledge()
        if knowledge_path:
            self.load_knowledge_file(knowledge_path, append=True)
        self._rebuild_index()

    def answer(self, query: str, history: Sequence) -> str:
        clean_query = query.strip()
        if not clean_query:
            return "请输入你的问题，我会尽力回答。"

        greeting_reply = self._handle_greeting(clean_query)
        if greeting_reply:
            return greeting_reply

        time_reply = self._handle_time(clean_query)
        if time_reply:
            return time_reply

        math_reply = self._handle_math(clean_query)
        if math_reply:
            return math_reply

        enriched_query = self._enrich_query_with_history(clean_query, history)
        best_item, best_score = self._retrieve_best_match(enriched_query)
        if best_item and best_score >= 0.2:
            source_hint = "" if best_item.source == "builtin" else f"\n\n（知识来源：{best_item.source}）"
            return f"{best_item.answer}{source_hint}"

        return (
            "我暂时没有找到足够匹配的答案。你可以：\n"
            "1. 换一种问法；\n"
            "2. 上传包含问答内容的 TXT / MD / CSV 文件；\n"
            "3. 在问题里补充更多背景信息。"
        )

    def load_knowledge_file(self, file_path: str, append: bool = True) -> int:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"知识文件不存在: {file_path}")

        suffix = path.suffix.lower()
        if suffix == ".csv":
            new_items = self._parse_csv(path)
        else:
            new_items = self._parse_text(path.read_text(encoding="utf-8"))
            for item in new_items:
                item.source = path.name

        if not append:
            self.knowledge_items = []
        self.knowledge_items.extend(new_items)
        self._rebuild_index()
        return len(new_items)

    def _default_knowledge(self) -> list[KnowledgeItem]:
        return [
            KnowledgeItem(
                question="什么是 Gradio",
                answer=(
                    "Gradio 是一个可以快速搭建机器学习或 AI Web 应用的 Python 库，"
                    "几行代码就能生成交互页面。"
                ),
            ),
            KnowledgeItem(
                question="怎么启动这个智能问答助手",
                answer="在项目目录执行 `python app.py`，然后在浏览器打开命令行提示的地址。",
            ),
            KnowledgeItem(
                question="你可以做什么",
                answer=(
                    "我可以进行基础问答、识别时间/日期问题、做简单数学表达式计算，"
                    "并基于你上传的知识文件进行检索回答。"
                ),
            ),
            KnowledgeItem(
                question="如何准备知识库",
                answer=(
                    "推荐使用 `Q:` 与 `A:` 的文本格式，或两列 CSV（第一列问题，第二列答案），"
                    "上传后即可生效。"
                ),
            ),
        ]

    def _parse_text(self, text: str) -> list[KnowledgeItem]:
        items: list[KnowledgeItem] = []
        blocks = re.split(r"\n\s*---+\s*\n", text.strip())
        for block in blocks:
            q_match = re.search(r"^\s*Q[:：]\s*(.+)$", block, flags=re.MULTILINE)
            a_match = re.search(r"^\s*A[:：]\s*(.+)$", block, flags=re.MULTILINE)
            if q_match and a_match:
                items.append(
                    KnowledgeItem(
                        question=q_match.group(1).strip(),
                        answer=a_match.group(1).strip(),
                        source="uploaded-text",
                    )
                )
        return items

    def _parse_csv(self, path: Path) -> list[KnowledgeItem]:
        items: list[KnowledgeItem] = []
        with path.open("r", encoding="utf-8") as fp:
            reader = csv.reader(fp)
            for row in reader:
                if len(row) < 2:
                    continue
                question = row[0].strip()
                answer = row[1].strip()
                if question and answer:
                    items.append(KnowledgeItem(question=question, answer=answer, source=path.name))
        return items

    def _rebuild_index(self) -> None:
        self._doc_tokens: list[list[str]] = [self._tokenize(item.question) for item in self.knowledge_items]
        total_docs = max(len(self._doc_tokens), 1)
        doc_freq: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            doc_freq.update(set(tokens))

        self._idf: dict[str, float] = {
            token: math.log((1 + total_docs) / (1 + freq)) + 1.0 for token, freq in doc_freq.items()
        }
        self._doc_vectors: list[dict[str, float]] = [self._tfidf_vector(tokens) for tokens in self._doc_tokens]

    def _retrieve_best_match(self, query: str) -> tuple[KnowledgeItem | None, float]:
        tokens = self._tokenize(query)
        if not tokens:
            return None, 0.0
        query_vector = self._tfidf_vector(tokens)

        best_score = 0.0
        best_item: KnowledgeItem | None = None
        for idx, doc_vector in enumerate(self._doc_vectors):
            score = self._cosine_similarity(query_vector, doc_vector)
            if score > best_score:
                best_score = score
                best_item = self.knowledge_items[idx]
        return best_item, best_score

    def _tfidf_vector(self, tokens: Iterable[str]) -> dict[str, float]:
        term_counts = Counter(tokens)
        total_terms = max(sum(term_counts.values()), 1)
        vector: dict[str, float] = {}
        for term, count in term_counts.items():
            idf = self._idf.get(term, 0.0)
            if idf == 0.0:
                continue
            vector[term] = (count / total_terms) * idf
        return vector

    def _cosine_similarity(self, vec1: dict[str, float], vec2: dict[str, float]) -> float:
        if not vec1 or not vec2:
            return 0.0
        numerator = sum(value * vec2.get(term, 0.0) for term, value in vec1.items())
        norm1 = math.sqrt(sum(value * value for value in vec1.values()))
        norm2 = math.sqrt(sum(value * value for value in vec2.values()))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return numerator / (norm1 * norm2)

    def _tokenize(self, text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.lower())

    def _handle_greeting(self, query: str) -> str | None:
        greeting_words = ["你好", "您好", "hello", "hi", "嗨", "早上好", "晚上好"]
        if any(word in query.lower() for word in greeting_words):
            return "你好！我是你的智能问答助手。你可以直接提问，也可以先上传你的知识库文件。"
        return None

    def _handle_time(self, query: str) -> str | None:
        q = query.lower()
        if any(word in q for word in ["现在几点", "当前时间", "time", "日期", "date", "今天几号"]):
            now = datetime.now()
            return f"当前时间是：{now:%Y-%m-%d %H:%M:%S}"
        return None

    def _handle_math(self, query: str) -> str | None:
        match = re.search(r"([-+*/().\d\s]{3,})", query)
        if not match:
            return None

        expr = match.group(1).strip()
        if not any(ch.isdigit() for ch in expr):
            return None

        try:
            value = self._safe_eval(expr)
            return f"计算结果：{expr} = {value}"
        except Exception:
            return None

    def _safe_eval(self, expr: str) -> float:
        node = ast.parse(expr, mode="eval")
        allowed_nodes = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Constant,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Pow,
            ast.Mod,
            ast.USub,
            ast.UAdd,
            ast.FloorDiv,
        )
        for child in ast.walk(node):
            if not isinstance(child, allowed_nodes):
                raise ValueError("unsupported expression")
        result = eval(compile(node, "<math>", "eval"), {"__builtins__": {}}, {})
        if isinstance(result, (int, float)):
            return round(float(result), 6)
        raise ValueError("unexpected math result")

    def _enrich_query_with_history(self, query: str, history: Sequence) -> str:
        if not history:
            return query

        short_query = len(query) <= 8
        followup_words = ["它", "这个", "那这个", "详细说", "展开", "再解释", "为什么"]
        if short_query or any(word in query for word in followup_words):
            last_user = self._extract_last_user_message(history)
            if last_user:
                return f"{last_user} {query}"
        return query

    def _extract_last_user_message(self, history: Sequence) -> str:
        if not history:
            return ""

        last_entry = history[-1]
        if isinstance(last_entry, dict):
            return str(last_entry.get("content", "")).strip()
        if isinstance(last_entry, (tuple, list)) and last_entry:
            return str(last_entry[0]).strip()
        return ""
