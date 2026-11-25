"""Optuna's distribution classes, converted to and from atune descriptions.

atune records a distribution as a description dict (``{"kind": "float", ...}``,
see :attr:`atune.FrozenTrial.distributions`). These classes give Optuna code the
objects it expects and convert both ways. Objects from a real ``optuna``
installation with the same class names are accepted wherever these are.
"""

from __future__ import annotations

import decimal
import math
import warnings
from collections.abc import Sequence
from typing import Any, Union

from . import _delegate
from ._compat import OptunaCompatMeta

__all__ = [
    "BaseDistribution",
    "CategoricalChoiceType",
    "CategoricalDistribution",
    "FloatDistribution",
    "IntDistribution",
]

CategoricalChoiceType = Union[None, bool, int, float, str]


def _numeric_internal_repr(distribution: Any, value: Any) -> float:
    """Optuna's checked conversion of a numeric parameter value to its float."""
    try:
        internal = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"'{value}' is not a valid type. float-castable value is expected."
        ) from error
    if math.isnan(internal):
        raise ValueError(f"`{value}` is invalid value.")
    if distribution.log and internal <= 0.0:
        raise ValueError(f"`{value}` is invalid value for the case log=True.")
    return internal


def _trimmed_high(
    low: Any, high: Any, step: Any, remainder: Any, stacklevel: int = 4
) -> Any:
    """Optuna's last on-step ``high``, warning as Optuna does when it moves.

    ``stacklevel`` points the warning at the code constructing the distribution,
    past the constructor and the metaclass ``__call__``.
    """
    if remainder == 0:
        return high
    trimmed = (high - low) // step * step + low
    shown = float(trimmed) if isinstance(trimmed, decimal.Decimal) else trimmed
    warnings.warn(
        f"The distribution is specified by [{low}, {high}] and step={step}, but the "
        f"range is not divisible by `step`. It will be replaced with [{low}, {shown}].",
        UserWarning,
        stacklevel=stacklevel,
    )
    return trimmed


def _check_float_range(low: float, high: float, log: bool, step: float | None) -> None:
    """Optuna's checks on a float range, raising ``ValueError`` where it does."""
    if log and step is not None:
        raise ValueError("The parameter `step` is not supported when `log` is true.")
    if low > high:
        raise ValueError(f"`low <= high` must hold, but got low={low} and high={high}.")
    if log and low <= 0.0:
        raise ValueError(
            f"`low > 0` must hold for a log distribution, but got low={low}."
        )
    if step is not None and step <= 0:
        raise ValueError(f"`step > 0` must hold, but got step={step}.")


def _float_trimmed_high(low: float, high: float, step: float) -> float:
    """:func:`_trimmed_high` in decimal, as Optuna trims a stepped float range."""
    d_low, d_high, d_step = (decimal.Decimal(str(v)) for v in (low, high, step))
    trimmed = _trimmed_high(d_low, d_high, d_step, (d_high - d_low) % d_step, 5)
    return high if trimmed is d_high else float(trimmed)


class BaseDistribution(metaclass=OptunaCompatMeta):
    """Base class of the facade's distributions.

    A facade distribution equals the real Optuna distribution with the same
    class name and attributes, and ``isinstance`` accepts either.
    """

    def single(self) -> bool:
        """Whether the distribution admits exactly one value."""
        raise NotImplementedError

    def _contains(self, value: Any) -> bool:
        raise NotImplementedError

    def _asdict(self) -> dict[str, Any]:
        return dict(vars(self))

    def __repr__(self) -> str:
        """Optuna's form: the class name and its public attributes, sorted."""
        public = sorted((k, v) for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({', '.join(f'{k}={v}' for k, v in public)})"

    def to_external_repr(self, param_value_in_internal_repr: float) -> Any:
        """Optuna's conversion from the internal float to the parameter value."""
        return param_value_in_internal_repr

    def to_internal_repr(self, param_value_in_external_repr: Any) -> float:
        """Optuna's checked conversion from a numeric value to the internal float."""
        return _numeric_internal_repr(self, param_value_in_external_repr)

    @classmethod
    def _recorded(cls, **attributes: Any) -> BaseDistribution:
        """A distribution as atune recorded it, already validated and trimmed.

        Re-running the constructor would trim a float range again: atune keeps
        the binary ``high`` of its own trim (``0.8999999999999999`` for
        ``[0, 1]`` with step 0.3), which the decimal trim would cut a step short.
        """
        distribution = cls.__new__(cls)
        vars(distribution).update(attributes)
        return distribution

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BaseDistribution):
            return NotImplemented
        if type(other).__name__ != type(self).__name__:
            return False
        return _identity(self) == _identity(other)

    def __hash__(self) -> int:
        return hash(_identity(self))


class FloatDistribution(BaseDistribution):
    """A float range, optionally logarithmic or stepped, as Optuna defines it."""

    def __init__(
        self, low: float, high: float, log: bool = False, step: float | None = None
    ) -> None:
        _check_float_range(low, high, log, step)
        self.low = float(low)
        self.high = float(
            high if step is None else _float_trimmed_high(low, high, step)
        )
        self.log = bool(log)
        self.step = None if step is None else float(step)

    def single(self) -> bool:
        if self.step is None:
            return self.low == self.high
        high, low = decimal.Decimal(str(self.high)), decimal.Decimal(str(self.low))
        return high - low < decimal.Decimal(str(self.step))

    def _contains(self, value: Any) -> bool:
        value = float(value)
        if self.step is None:
            return self.low <= value <= self.high
        k = (value - self.low) / self.step
        return self.low <= value <= self.high and abs(k - round(k)) < 1.0e-8


class IntDistribution(BaseDistribution):
    """An integer range, optionally logarithmic or stepped, as Optuna defines it."""

    def __init__(self, low: int, high: int, log: bool = False, step: int = 1) -> None:
        if log and step != 1:
            raise ValueError("Samplers do not support `step != 1` with `log=True`.")
        if low > high:
            raise ValueError(
                f"`low <= high` must hold, but got low={low} and high={high}."
            )
        if log and low < 1:
            raise ValueError(
                f"`low >= 1` must hold for a log distribution, but got low={low}."
            )
        if step <= 0:
            raise ValueError(f"`step > 0` must hold, but got step={step}.")
        self.low = int(low)
        self.step = int(step)
        self.high = _trimmed_high(
            self.low, int(high), self.step, (int(high) - self.low) % self.step
        )
        self.log = bool(log)

    def single(self) -> bool:
        # A log range has step 1, so this is also Optuna's ``low == high`` there.
        return self.high - self.low < self.step

    def to_external_repr(self, param_value_in_internal_repr: float) -> int:
        return int(param_value_in_internal_repr)

    def _contains(self, value: Any) -> bool:
        return self.low <= value <= self.high and (value - self.low) % self.step == 0


class CategoricalDistribution(BaseDistribution):
    """A finite choice set, as Optuna defines it.

    atune stores a choice that is ``None``, ``bool``, ``int``, finite ``float``
    or ``str``; Optuna's choice type is the same set. ``None`` is refused when a
    study records it, because atune has no null payload.
    """

    def __init__(self, choices: Sequence[CategoricalChoiceType]) -> None:
        if len(choices) == 0:
            raise ValueError("The `choices` must contain one or more elements.")
        self.choices = tuple(choices)

    def single(self) -> bool:
        return len(self.choices) == 1

    def _contains(self, value: Any) -> bool:
        return any(
            type(choice) is type(value) and choice == value for choice in self.choices
        )

    def to_external_repr(self, param_value_in_internal_repr: float) -> Any:
        return self.choices[int(param_value_in_internal_repr)]

    def to_internal_repr(self, param_value_in_external_repr: Any) -> float:
        """The choice's index. A NaN finds a NaN choice, as in Optuna 5.1.0;
        ``True`` and ``1`` stay distinct choices."""
        value = param_value_in_external_repr
        for index, choice in enumerate(self.choices):
            if type(choice) is type(value) and (
                choice == value or _both_nan(choice, value)
            ):
                return float(index)
        raise ValueError(f"'{value}' not in {self.choices}.")

    def __repr__(self) -> str:
        return f"CategoricalDistribution(choices={self.choices})"


def _both_nan(choice: Any, value: Any) -> bool:
    """``True`` for two float NaNs, which compare unequal to each other."""
    return isinstance(choice, float) and math.isnan(choice) and math.isnan(value)


def _identity(distribution: Any) -> tuple[Any, ...]:
    """What makes two distributions equal: class name and typed attributes."""
    description = _to_atune(distribution)
    if description["kind"] == "categorical":
        return (
            "categorical",
            tuple((type(choice).__name__, choice) for choice in description["choices"]),
        )
    return tuple(sorted(description.items()))


def _to_atune(distribution: Any) -> dict[str, Any]:
    """Return the atune description dict for an Optuna-style distribution.

    Accepts this module's classes, a real Optuna distribution of the same name,
    or an atune description dict, which is returned as a copy.
    """
    if isinstance(distribution, dict):
        return dict(distribution)
    kind = type(distribution).__name__
    if kind == "FloatDistribution":
        return {
            "kind": "float",
            "low": float(distribution.low),
            "high": float(distribution.high),
            "log": bool(distribution.log),
            "step": None if distribution.step is None else float(distribution.step),
        }
    if kind == "IntDistribution":
        return {
            "kind": "int",
            "low": int(distribution.low),
            "high": int(distribution.high),
            "log": bool(distribution.log),
            "step": int(distribution.step),
        }
    if kind == "CategoricalDistribution":
        return {"kind": "categorical", "choices": list(distribution.choices)}
    raise TypeError(
        f"unsupported distribution {distribution!r}; use FloatDistribution, "
        "IntDistribution or CategoricalDistribution"
    )


def _from_atune(description: dict[str, Any]) -> BaseDistribution:
    """Return the Optuna-style distribution for an atune description dict."""
    kind = description["kind"]
    if kind == "float":
        step = description["step"]
        return FloatDistribution._recorded(
            low=float(description["low"]),
            high=float(description["high"]),
            log=bool(description["log"]),
            step=None if step is None else float(step),
        )
    if kind == "int":
        return IntDistribution._recorded(
            low=int(description["low"]),
            high=int(description["high"]),
            log=bool(description["log"]),
            step=int(description["step"]),
        )
    if kind == "categorical":
        return CategoricalDistribution(description["choices"])
    if kind == "bool":
        return CategoricalDistribution((False, True))
    raise ValueError(f"unsupported atune distribution kind: {kind!r}")


__getattr__ = _delegate.forwarder("optuna.distributions")
