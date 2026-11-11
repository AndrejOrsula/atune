"""Run Optuna code on atune by changing one import.

Replace ``import optuna`` with::

    import atune.optuna as optuna

and a script written for Optuna 5 runs on atune's Rust optimizer: the same
``create_study``/``optimize``/``ask``/``tell`` calls, the same ``Trial``
methods, the sampler and pruner classes, distributions, ``TrialState``,
``TrialPruned``, ``logging`` and ``exceptions``. ``from optuna.x import y``
becomes ``from atune.optuna.x import y``. Importing this package does not
import Optuna.

The aim is that *any* Optuna code runs, so nothing is refused outright:

* What atune does, it does natively, with Optuna's defaults and semantics.
* A study whose configuration needs a feature atune lacks (a custom sampler,
  an option such as ``TPESampler(gamma=...)``, an Optuna database or journal)
  runs on a real Optuna installation behind the same interface, and the
  facade warns once with :class:`~atune.optuna.exceptions.OptunaFallbackWarning`
  saying why and how to stay on atune. :func:`set_fallback` turns this off.
* Names the facade does not define (``optuna.integration``,
  ``optuna.visualization``, ``optuna.artifacts``, ...) come from real Optuna;
  their functions accept facade studies, trials and distributions.

The deliberate differences are listed in the migration guide
(``docs/howto/migrate-from-optuna.md``). Everything atune adds stays
reachable: facade objects forward unknown attributes to the wrapped atune
objects, ``create_study`` passes extra keywords to :func:`atune.create_study`,
and ``atune.samplers``/``atune.schedulers`` handles are accepted as
``sampler=``/``pruner=``.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from types import ModuleType
from typing import Any

from . import _delegate
from . import distributions as distributions
from . import exceptions as exceptions
from . import importance as importance
from . import logging as logging
from . import pruners as pruners
from . import samplers as samplers
from . import storages as storages
from . import study as study
from . import trial as trial
from . import visualization as visualization
from ._adapter import to_optuna_study as to_optuna_study
from ._fallback import get_fallback as get_fallback
from ._fallback import set_fallback as set_fallback
from .exceptions import TrialPruned as TrialPruned
from .study import Study as Study
from .study import copy_study as copy_study
from .study import create_study as create_study
from .study import delete_study as delete_study
from .study import get_all_study_names as get_all_study_names
from .study import get_all_study_summaries as get_all_study_summaries
from .study import load_study as load_study
from .trial import Trial as Trial
from .trial import create_trial as create_trial

__all__ = [
    "Study",
    "Trial",
    "TrialPruned",
    "copy_study",
    "create_study",
    "create_trial",
    "delete_study",
    "distributions",
    "exceptions",
    "get_all_study_names",
    "get_fallback",
    "get_all_study_summaries",
    "importance",
    "load_study",
    "logging",
    "pruners",
    "samplers",
    "set_fallback",
    "storages",
    "study",
    "to_optuna_study",
    "trial",
    "visualization",
]


__getattr__ = _delegate.forwarder("optuna")


def _optuna_lacks(real: str) -> bool:
    """Whether an installed Optuna has no module ``real``."""
    try:
        return (
            importlib.util.find_spec("optuna") is not None
            and importlib.util.find_spec(real) is None
        )
    except ImportError:  # a parent package of ``real`` is missing
        return True
    except ValueError:  # registered lazily, without a spec: it exists
        return False


class _OptunaSubmodules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import ``atune.optuna.<sub>`` as Optuna's ``optuna.<sub>`` when the facade lacks it.

    So ``from atune.optuna.integration import LightGBMPruningCallback`` works
    like ``from optuna.integration import ...``. It runs after the regular
    finders, so the facade's own modules always win.
    """

    _PREFIX = __name__ + "."

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if not fullname.startswith(self._PREFIX):
            return None
        # Without Optuna the loader raises the install hint; with Optuna, a
        # name it does not have either is the usual ModuleNotFoundError.
        if _optuna_lacks("optuna." + fullname[len(self._PREFIX) :]):
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec: Any) -> ModuleType:
        from . import _delegate

        return _delegate.optuna_module("optuna." + spec.name[len(self._PREFIX) :])

    def exec_module(self, module: ModuleType) -> None:
        """The module is real Optuna's, already executed."""


if not any(isinstance(finder, _OptunaSubmodules) for finder in sys.meta_path):
    sys.meta_path.append(_OptunaSubmodules())
