"""External baseline availability checks.

No baseline result is fabricated.  A baseline is reported as available only
when its implementation is actually importable/executable in the environment;
otherwise the runner records the missing dependency.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from typing import Dict, List, Optional

from pydantic import Field

from ..models import ResearchModel


class BaselineStatus(ResearchModel):
    name: str
    available: bool = False
    reason: str = ""
    command: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class BaranBaseline:
    """Baran adapter placeholder with an honest availability check."""

    name = "baran"

    def __init__(self, command: Optional[str] = None):
        self.command = command or os.getenv("BARAN_COMMAND")

    def status(self) -> BaselineStatus:
        if self.command and shutil.which(self.command):
            return BaselineStatus(
                name=self.name,
                available=True,
                reason="command found",
                command=self.command,
                notes=[
                    "A full Baran run additionally requires its official "
                    "dataset preprocessing and 20 labelled-tuple supervision; "
                    "these must be verified before reporting a comparison."
                ],
            )
        if importlib.util.find_spec("baran") is not None:
            return BaselineStatus(
                name=self.name,
                available=True,
                reason="python module 'baran' is importable",
                notes=[
                    "The importable module must still be checked against the "
                    "official Baran implementation and supervision protocol."
                ],
            )
        return BaselineStatus(
            name=self.name,
            available=False,
            reason=(
                "Baran implementation is unavailable (set BARAN_COMMAND or "
                "install an importable official implementation)"
            ),
        )

    def run(self, *args, **kwargs):
        status = self.status()
        if not status.available:
            raise RuntimeError(status.reason)
        raise NotImplementedError(
            "Baran execution requires the official preprocessing and "
            "20-labelled-tuple protocol; configure it explicitly before use."
        )


def discover_external_baselines() -> Dict[str, BaselineStatus]:
    return {baseline.name: baseline.status() for baseline in [BaranBaseline()]}


__all__ = [
    "BaranBaseline",
    "BaselineStatus",
    "discover_external_baselines",
]
