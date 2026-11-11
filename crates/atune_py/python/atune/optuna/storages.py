"""Optuna's storage names, resolved to atune storage specs.

atune storage is one study per spec: ``":memory:"``, a ``*.atj`` journal, a
``*.db`` SQLite file or ``atune://host:port``. The facade resolves Optuna's
spellings as follows:

* ``None`` is a new in-memory study. An :class:`InMemoryStorage` object holds
  any number of named in-memory studies, as Optuna's does, so ``load_study``,
  ``get_all_study_names`` and ``delete_study`` work on it.
* ``"sqlite:///path.db"`` and ``RDBStorage("sqlite:///path.db")`` are the atune
  SQLite file ``path.db`` (atune's own schema). An existing file that Optuna
  wrote is opened by real Optuna instead, unchanged; ``copy_study`` copies its
  history into an atune file. An ``RDBStorage`` option only SQLAlchemy honors
  (``engine_kwargs``, heartbeats and their callbacks, ``skip_*``) also runs the
  study on real Optuna, so no option is dropped.
* Server URLs (``postgresql://``, ``mysql://``), Optuna's
  :class:`JournalStorage` and Optuna's own storage objects run on real Optuna
  (see :func:`atune.optuna.set_fallback`).
* Any other string is passed through as an atune spec.
"""

from __future__ import annotations

from typing import Any

from . import _delegate
from ._compat import OptunaCompatMeta

# Optuna's own submodules (``optuna.storages.journal``, ``optuna.samplers.nsgaii``,
# ...) import through this name; see ``atune.optuna._OptunaSubmodules``.
__path__: list[str] = []

__all__ = [
    "BaseStorage",
    "InMemoryStorage",
    "JournalFileStorage",
    "JournalStorage",
    "RDBStorage",
]


class BaseStorage(metaclass=OptunaCompatMeta):
    """Base class of the facade's storages."""

    _spec: str


class InMemoryStorage(BaseStorage):
    """Process-local studies, any number per storage object, as in Optuna."""

    def __init__(self) -> None:
        self._spec = ":memory:"
        self._studies: dict[str, Any] = {}


class RDBStorage(BaseStorage):
    """An SQLAlchemy-style URL; ``sqlite:///`` is atune's SQLite, the rest run on Optuna."""

    def __init__(
        self,
        url: str,
        engine_kwargs: dict[str, Any] | None = None,
        skip_compatibility_check: bool = False,
        *,
        heartbeat_interval: int | None = None,
        grace_period: int | None = None,
        heartbeat_stale_trial_callback: Any = None,
        failed_trial_callback: Any = None,
        skip_table_creation: bool = False,
    ) -> None:
        from ._fallback import url_reason

        self.url = url
        self._spec = _url_to_spec(url)
        reason = url_reason(url)
        leases = "leave it unset; atune reclaims stale trials through leases"
        for keyword, is_set, alternative in (
            ("heartbeat_interval", heartbeat_interval is not None, leases),
            ("grace_period", grace_period is not None, leases),
            (
                "heartbeat_stale_trial_callback",
                heartbeat_stale_trial_callback is not None,
                leases,
            ),
            ("failed_trial_callback", failed_trial_callback is not None, leases),
            ("engine_kwargs", bool(engine_kwargs), _NO_SQLALCHEMY),
            ("skip_compatibility_check", skip_compatibility_check, _NO_SQLALCHEMY),
            ("skip_table_creation", skip_table_creation, _NO_SQLALCHEMY),
        ):
            if is_set and reason is None:
                reason = (f"RDBStorage({keyword}=...)", alternative)
        if reason is not None:
            self._needs_optuna = reason


_NO_SQLALCHEMY = (
    "leave it unset; atune opens sqlite:/// URLs itself, without SQLAlchemy, "
    "and manages its own schema"
)


class JournalStorage(BaseStorage):
    """Optuna's journal file format; studies on it run on real Optuna.

    For an atune journal pass a path such as ``storage="study.atj"``; import an
    existing Optuna journal with :func:`atune.import_optuna_journal`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._needs_optuna = (
            "Optuna's JournalStorage",
            "pass an atune journal path such as storage='study.atj', and import "
            "Optuna journals with atune.import_optuna_journal(path, storage)",
        )
        self._spec = ""


JournalFileStorage = JournalStorage


def _url_to_spec(url: str) -> str:
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///") :]
        return ":memory:" if path in ("", ":memory:") else path
    return url


def _spec(storage: Any) -> str:
    """Return the atune storage spec for an Optuna-style ``storage`` argument."""
    if storage is None:
        return ":memory:"
    spec = getattr(storage, "_spec", None)
    if isinstance(spec, str) and isinstance(storage, BaseStorage):
        return spec
    if isinstance(storage, str):
        return _url_to_spec(storage)
    raise TypeError(
        f"storage must be None, a URL or atune spec string, or an atune.optuna storage; got {storage!r}"
    )


__getattr__ = _delegate.forwarder("optuna.storages")
