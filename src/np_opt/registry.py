"""Orthogonal puzzle registry with duplicate guards and typed lookup (K6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry[T: Callable[..., Any]]:
    """Name-to-callable registry enforcing explicit, orthogonal component lookup."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        """Decorator registering a component under a unique key."""

        def decorator(fn: T) -> T:
            if not key or not key.strip():
                raise ValueError(f"{self.name}: registry key must be non-empty")
            if key in self._items:
                raise KeyError(f"{self.name}: duplicate registration for {key!r}")
            self._items[key] = fn
            return fn

        return decorator

    def register_instance(self, key: str, fn: T) -> None:
        """Imperatively register a callable under a unique key."""
        if key in self._items:
            raise KeyError(f"{self.name}: duplicate registration for {key!r}")
        self._items[key] = fn

    def get(self, key: str) -> T:
        """Retrieve registered callable or raise KeyError with available keys."""
        if key not in self._items:
            avail = ", ".join(sorted(self._items))
            raise KeyError(f"{self.name}: unknown key {key!r} (available: [{avail}])")
        return self._items[key]

    def build(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Construct or invoke the registered component."""
        return self.get(key)(*args, **kwargs)

    def keys(self) -> list[str]:
        """Return sorted registered component names."""
        return sorted(self._items)

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)


SPARSIFIERS: Registry[Callable[..., Any]] = Registry("sparsifiers")
ROUTING_PUZZLES: Registry[Callable[..., Any]] = Registry("routing_puzzles")
SAT_PUZZLES: Registry[Callable[..., Any]] = Registry("sat_puzzles")
SOLVERS: Registry[Callable[..., Any]] = Registry("solvers")
