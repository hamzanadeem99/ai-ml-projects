"""Who is calling: the authenticated principal and the approval rule."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings


@dataclass(frozen=True)
class Principal:
    name: str
    groups: tuple[str, ...]
    id: str  # stable, non-secret identifier used for rate limiting, ownership and audit


def is_approver(principal: Principal, settings: Settings) -> bool:
    return bool(set(principal.groups) & set(settings.approver_group_list))
