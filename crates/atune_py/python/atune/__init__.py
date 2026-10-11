"""Public Python package for the native :mod:`atune.atune` extension."""

# isort: off
# Importing the extension creates and registers these three dynamic submodules.
# This order is executable package initialization, not cosmetic sorting.
from .atune import *  # noqa: F403 - the extension's __all__ owns this facade
from .atune import __all__ as _extension_all
from .atune import __doc__ as __doc__
from .atune import __version__ as __version__
from . import samplers as samplers
from . import schedulers as schedulers
from . import pb2 as pb2

# isort: on

__all__ = [*_extension_all]
if "pb2" not in __all__:
    __all__.append("pb2")
if "samplers" not in __all__:
    __all__.append("samplers")
if "schedulers" not in __all__:
    __all__.append("schedulers")
