"""Conversation memory in the shared KV store (DynamoDB on AWS), so a follow-up
question can land on any instance. Sessions expire after SESSION_TTL_DAYS."""
import time
import uuid
from typing import Dict, List, Optional

from backend.core.config import settings
from backend.core.storage import get_kv_store


class ConversationMemory:
    MAX_TURNS_PER_SESSION = 50

    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _key(session_id: str) -> str:
        return f"session#{session_id}"

    @staticmethod
    def _expiry() -> float:
        return time.time() + settings.SESSION_TTL_DAYS * 86400

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        get_kv_store().put(self._key(session_id), {"turns": [], "expires_at": self._expiry()})
        return session_id

    def add_turns(self, session_id: str, turns: List[Dict]):
        # Read-modify-write: two simultaneous requests in the *same* session
        # could drop one turn. Acceptable for chat history; not for counters.
        kv = get_kv_store()
        item = kv.get(self._key(session_id)) or {"turns": []}
        stamped = [{**t, "timestamp": time.time()} for t in turns]
        kv.put(self._key(session_id), {
            "turns": (item["turns"] + stamped)[-self.MAX_TURNS_PER_SESSION:],
            "expires_at": self._expiry(),  # sliding expiry
        })

    def add_turn(self, session_id: str, role: str, content: str):
        self.add_turns(session_id, [{"role": role, "content": content}])

    def get_history(self, session_id: str, last_n: int = 6) -> List[Dict]:
        item = get_kv_store().get(self._key(session_id))
        return item["turns"][-last_n:] if item else []

    def contextualize(self, session_id: Optional[str], query: str) -> str:
        """Prefix the query with the session's recent user turns so follow-up
        questions ("and how is it reranked?") retrieve the right context."""
        if not session_id:
            return query
        previous = [h["content"][:100] for h in self.get_history(session_id, last_n=4) if h["role"] == "user"]
        return " ".join(previous + [query]) if previous else query

    def record_exchange(self, session_id: Optional[str], query: str, answer: str):
        if session_id:
            self.add_turns(session_id, [{"role": "user", "content": query}, {"role": "assistant", "content": answer}])
