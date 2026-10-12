"""Utilities to silence noisy PySCF logging during calculations."""

from __future__ import annotations

import contextlib
import functools
import io

from pyscf import lib as pyscf_lib


def suppress_pyscf_logs(func):
    """Decorator that mutes PySCF log output while the wrapped function runs."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        helpers = ("debug", "info", "note", "warn", "warning", "log")
        originals = {name: getattr(pyscf_lib.logger, name, None) for name in helpers}
        for name, original in originals.items():
            if original is not None:
                setattr(pyscf_lib.logger, name, lambda *a, **k: None)

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return func(*args, **kwargs)
            finally:
                for name, original in originals.items():
                    if original is not None:
                        setattr(pyscf_lib.logger, name, original)

    return wrapper
