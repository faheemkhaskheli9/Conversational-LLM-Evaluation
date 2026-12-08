"""Offline, deterministic conversation evaluation primitives."""
from __future__ import annotations

import copy
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ROLES = frozenset({"user", "assistant", "system"})

# Scripts written without spaces between words: word boundaries are not
# meaningful there, so terms in these scripts match as substrings.
_UNSPACED_SCRIPTS = ("CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, str):
            raise TypeError("Role must be text")
        if self.role not in ROLES:
            raise ValueError(f"Unsupported role: {self.role!r}")
        if not isinstance(self.content, str):
            raise TypeError("Content must be text")


@dataclass(frozen=True)
class EndpointContract:
    message_key: str = "message"
    history_key: str = "history"
    attributes_key: str = "attributes"
    response_path: tuple[str, ...] = ("response",)

    def __post_init__(self) -> None:
        keys = (self.message_key, self.history_key, self.attributes_key)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError("Request keys must be text")
        if not all(k.strip() for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("Request keys must be distinct and nonempty")
        path = self.response_path
        if isinstance(path, (str, bytes)) or not isinstance(path, Sequence):
            raise TypeError("Response path must be a sequence of keys")
        if not path:
            raise ValueError("Response path must not be empty")
        if not all(isinstance(k, str) and k for k in path):
            raise ValueError("Response path keys must be nonempty text")
        object.__setattr__(self, "response_path", tuple(path))

    def build(self, message: str, history: Iterable[Message], attributes: Mapping[str, Any]) -> dict:
        if not isinstance(message, str):
            raise TypeError("Message must be text")
        if isinstance(history, (str, bytes, Mapping)) or not isinstance(history, Iterable):
            raise TypeError("History must be a sequence of Message")
        history = list(history)
        if not all(isinstance(m, Message) for m in history):
            raise TypeError("History items must be Message")
        if not isinstance(attributes, Mapping):
            raise TypeError("Attributes must be a mapping")
        return {
            self.message_key: message,
            self.history_key: [{"role": m.role, "content": m.content} for m in history],
            self.attributes_key: copy.deepcopy(dict(attributes)),
        }

    def parse(self, payload: Any) -> str:
        value = payload
        for key in self.response_path:
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"Missing response path: {'.'.join(self.response_path)}")
            value = value[key]
        if not isinstance(value, str):
            raise ValueError("Response must be text")
        return value


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _is_word_char(ch: str) -> bool:
    if not (ch.isalnum() or ch == "_"):
        return False
    name = unicodedata.name(ch, "")
    return not name.startswith(_UNSPACED_SCRIPTS)


def _contains_term(text: str, term: str) -> bool:
    """Match `term` in `text`, requiring word boundaries only where the term edge is a word character."""
    check_start, check_end = _is_word_char(term[0]), _is_word_char(term[-1])
    start = text.find(term)
    while start != -1:
        end = start + len(term)
        ok_start = not check_start or start == 0 or not _is_word_char(text[start - 1])
        ok_end = not check_end or end == len(text) or not _is_word_char(text[end])
        if ok_start and ok_end:
            return True
        start = text.find(term, start + 1)
    return False


def _normalize_terms(required_terms: Iterable[str]) -> list[str]:
    if isinstance(required_terms, (str, bytes)) or not isinstance(required_terms, Iterable):
        raise TypeError("Required terms must be a sequence of text, not a single string")
    terms: list[str] = []
    for term in required_terms:
        if not isinstance(term, str):
            raise TypeError("Required terms must be text")
        normalized = _normalize(term).strip()
        if not normalized:
            raise ValueError("Required terms must be nonempty")
        if normalized not in terms:
            terms.append(normalized)
    return terms


def evaluate(history: Iterable[Message], required_terms: Iterable[str] = ()) -> dict:
    """Score assistant replies.

    `nonempty_ratio` is None when there are no assistant replies and
    `required_term_ratio` is None when no terms are requested; 0.0 means
    evaluated and failed. A term counts as present when
    any single assistant reply contains it as a whole word (case-insensitive).
    """
    if isinstance(history, (str, bytes, Mapping)) or not isinstance(history, Iterable):
        raise TypeError("History must be a sequence of Message")
    history = list(history)
    if not all(isinstance(m, Message) for m in history):
        raise TypeError("History items must be Message")
    terms = _normalize_terms(required_terms)
    replies = [m.content for m in history if m.role == "assistant"]
    normalized = [_normalize(r) for r in replies]
    return {
        "assistant_turns": len(replies),
        "nonempty_ratio": sum(bool(r.strip()) for r in replies) / len(replies) if replies else None,
        "required_term_ratio": (
            sum(any(_contains_term(r, t) for r in normalized) for t in terms) / len(terms)
            if terms else None
        ),
    }
