"""Run CIAO tools from their conda environment.

profiterol does not need CIAO in its own environment: the tools run as
subprocesses with the environment of `env` (a conda environment holding
CIAO, read once with `conda run`). Each product folder gets its own
parameter files (PFILES), so that runs in parallel do not clash, and a
`ciao.log` with every command and its output. The standard input is
closed: a tool asking for a parameter fails instead of waiting.
"""

import json
import os
import shlex
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


def _conda():
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if conda is None:
        raise RuntimeError(
            "conda not found: CIAO runs from a conda environment (set "
            "CONDA_EXE or put conda on the PATH)."
        )
    return conda


@lru_cache
def environment(env):
    """Environment variables of the conda environment `env`, with CIAO."""
    probe = "import json, os; print(json.dumps(dict(os.environ)))"
    out = subprocess.run(
        [_conda(), "run", "-n", env, "python", "-c", probe],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    if out.returncode != 0:
        raise RuntimeError(
            f"Cannot use the conda environment {env!r}: "
            f"{out.stderr.strip() or out.stdout.strip()}"
        )
    variables = json.loads(out.stdout.strip().splitlines()[-1])
    if "ASCDS_INSTALL" not in variables:
        raise RuntimeError(f"The conda environment {env!r} has no CIAO.")
    return variables


def _value(value):
    """Format a parameter value as CIAO reads it."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ",".join(_value(v) for v in value)
    return str(value)


class Runner:
    """Run CIAO tools in `folder`, logging to `folder/ciao.log`."""

    def __init__(self, env, folder):
        self.folder = Path(folder)
        variables = dict(environment(env))
        pfiles = self.folder / "pfiles"
        pfiles.mkdir(parents=True, exist_ok=True)
        system = variables.get("PFILES", "").split(";", 1)[-1]
        variables["PFILES"] = f"{pfiles};{system}"
        tmp = self.folder / "tmp"
        tmp.mkdir(exist_ok=True)
        variables["ASCDS_WORK_PATH"] = str(tmp)
        self.variables = variables
        self.log = self.folder / "ciao.log"

    def __call__(self, tool, *args, **params):
        """Run `tool` with positional `args` and `name=value` params."""
        cmd = [tool, *map(str, args)]
        cmd += [f"{k}={_value(v)}" for k, v in params.items()]
        out = subprocess.run(
            cmd, cwd=self.folder, env=self.variables,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )
        with open(self.log, "a") as log:
            log.write(f"$ {shlex.join(cmd)}\n{out.stdout}\n")
        if out.returncode != 0:
            tail = "\n".join(out.stdout.strip().splitlines()[-8:])
            raise RuntimeError(
                f"{tool} failed (exit code {out.returncode}):\n{tail}\n"
                f"Full log: {self.log}"
            )
        return out.stdout

    def cleanup(self):
        """Remove the parameter files and the scratch folder."""
        for name in ("pfiles", "tmp"):
            shutil.rmtree(self.folder / name, ignore_errors=True)
