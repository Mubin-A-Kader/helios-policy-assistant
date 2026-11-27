"""Demo user directory. In production this would come from SSO group claims."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

USERS_PATH = Path(__file__).resolve().parent.parent / "users.yaml"


@dataclass(frozen=True)
class User:
    user_id: str
    groups: list[str] = field(default_factory=list)
    leave_days: float = 0
    role: str = "employee"


@lru_cache
def load_users(path: Path = USERS_PATH) -> dict[str, User]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return {
        uid: User(user_id=uid, groups=list(v.get("groups", [])), leave_days=v.get("leave_days", 0),
                  role=v.get("role", "employee"))
        for uid, v in raw.items()
    }


def get_user(user_id: str) -> User | None:
    return load_users().get(user_id)
