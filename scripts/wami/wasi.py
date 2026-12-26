"""Runs a WASI command module under ``toolchain/wasi-executor`` (node:wasi)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import toolchain
from .env import ProjectEnv
from .runner import run_captured

# Printed on stderr by run_wasi.mjs when the guest did not exit on its own.
_EXECUTOR_REPORT = re.compile(
    r"^wasi-executor: (?P<kind>trap|invalid-module|usage): (?P<reason>.*)$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class WasiRun:
    exit_code: int | None
    stdout: str
    stderr: str
    seconds: float

    @property
    def timed_out(self) -> bool:
        return self.exit_code is None

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0

    @property
    def executor_report(self) -> str | None:
        """``"trap: unreachable"`` and the like, when the guest did not exit."""
        found = _EXECUTOR_REPORT.search(self.stderr)
        return f"{found['kind']}: {found['reason']}" if found else None


def run_wasi_module(
    env: ProjectEnv,
    module: Path,
    *,
    timeout: float,
    args: tuple[str, ...] = (),
    preopens: Mapping[str, Path] | None = None,
) -> WasiRun:
    """Run ``module``; ``preopens`` maps guest directories to host directories."""
    directories = [f"--dir={guest}={host}" for guest, host in (preopens or {}).items()]
    captured = run_captured(
        [
            toolchain.find_on_path("node"),
            env.wasi_executor,
            *directories,
            "--",
            module,
            *args,
        ],
        step_name="wasi-executor",
        timeout=timeout,
    )
    return WasiRun(
        exit_code=captured.returncode,
        stdout=captured.stdout,
        stderr=captured.stderr,
        seconds=captured.seconds,
    )
