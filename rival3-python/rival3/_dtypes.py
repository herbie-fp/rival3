"""Immutable output types with optional rounding configuration."""

from dataclasses import dataclass
from typing import Optional


_UNSET = object()
_ROUNDINGS = ("nearest", "up", "down", "toward_zero", "away_zero")


@dataclass(frozen=True, repr=False)
class _DType:
    name: str
    rnd: Optional[str] = None

    def __post_init__(self):
        if self.name not in ("float64", "int64", "bool"):
            raise ValueError("Unknown output dtype")
        if self.name == "bool":
            if self.rnd is not None:
                raise ValueError("Boolean outputs do not support rounding")
        elif self.rnd not in _ROUNDINGS:
            raise ValueError(f"rnd must be one of {', '.join(_ROUNDINGS)}")

    def __call__(self, *, rnd=_UNSET):
        if rnd is _UNSET:
            return self
        if self.name == "bool":
            raise ValueError("Boolean outputs do not support rounding")
        return _DType(self.name, rnd)

    def __repr__(self):
        if self.rnd in (None, "nearest"):
            return f"r.{self.name}"
        return f"r.{self.name}(rnd={self.rnd!r})"


float64 = _DType("float64", "nearest")
int64 = _DType("int64", "nearest")
bool = _DType("bool")

__all__ = ["float64", "int64", "bool"]
