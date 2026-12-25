"""Platform-specific scheduling via crontab (Unix) and schtasks (Windows)."""

from __future__ import annotations

import logging
import platform
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from reporadar.config import DEFAULT_CONFIG_NAME
from reporadar.executables import find_on_path

logger = logging.getLogger(__name__)

TASK_NAME = "RepoRadar"
CRON_MARKER = "# RepoRadar scheduled run"
SCHTASKS_COMMAND_LIMIT = 253  # characters of /TR that schtasks keeps; it cuts the rest in silence


@dataclass
class ScheduledTask:
    cron_expr: str
    command: str
    platform: str


def _detect_platform() -> str:
    """Return 'windows' or 'unix'."""
    return "windows" if platform.system() == "Windows" else "unix"


def _rr_executable() -> str:
    """The absolute path of `rr`: the running one, the one beside this Python, or PATH's.

    PATH comes last because it can hold another program of that name: `rr` is also a debugger,
    and a job that starts the debugger never runs. Links are not followed, because the link is
    what survives an upgrade.

    Never the bare name. The job runs in the repository, and Windows looks there before PATH, so
    a file called `rr.bat` in a repository somebody else wrote would be what runs.
    """
    name = "rr.exe" if sys.platform == "win32" else "rr"
    running = Path(sys.argv[0]).absolute()  # pip's launcher on Windows drops the `.exe`
    beside = Path(sys.executable)
    for path in ([running] if running.stem == "rr" else []) + [beside]:
        if path.with_name(name).is_file():
            return str(path.with_name(name))
    if found := find_on_path("rr"):
        return found
    raise FileNotFoundError("the `rr` command is not on PATH")


def _steps(config_path: str, workdir: str) -> list[list[str]]:
    """The two commands of a scheduled run, to be run in *workdir*."""
    rr = _rr_executable()
    # `rr` finds the default file from the directory, and Windows limits the command's length.
    default = Path(workdir) / DEFAULT_CONFIG_NAME
    config = [] if Path(config_path) == default else ["--config", config_path]
    return [[rr, "update", *config], [rr, "digest", *config]]


def _cron_command(config_path: str, workdir: str) -> str:
    """The crontab command. The `cd` is what makes it this repository's run.

    cron starts in the home directory, and `repo_path: .` is resolved against the working
    directory: without the `cd` the job profiled the home directory, sent its words to arXiv
    and wrote a digest there.
    """
    steps = " && ".join(shlex.join(step) for step in _steps(config_path, workdir))
    # cron reads an unescaped % as the end of the command, even inside quotes.
    return f"cd {shlex.quote(workdir)} && {steps}".replace("%", r"\%")


def _schtasks_command(config_path: str, workdir: str) -> str:
    """The Task Scheduler command, through `cmd` because it starts a program and not a shell.

    Without `cmd`, `rr update` was handed `&&` and everything after it as arguments and exited.
    """

    def quoted(step: list[str]) -> str:
        return " ".join(f'"{part}"' if "\\" in part or " " in part else part for part in step)

    steps = " && ".join(quoted(step) for step in _steps(config_path, workdir))
    # /s makes cmd strip exactly the outer pair of quotes and keep the inner ones.
    return f'cmd /s /c "cd /d "{workdir}" && {steps}"'


# ── Unix (crontab) ──────────────────────────────────────────────────


def _get_current_crontab() -> str:
    """Read the current user crontab.

    ``surrogateescape``, not ``replace``, and the pairing with `_set_crontab` is the
    reason. `add_cron_job` reads this, filters our own lines out, and writes the rest
    BACK — so every byte here belongs to a cron entry we do not own. Bare ``text=True``
    lets one undecodable byte kill the reader thread, which `subprocess.run` prints and
    swallows, leaving ``stdout`` unset for `splitlines()` to crash on. ``replace`` would
    be worse than the crash: it turns the user's other entries into U+FFFD and then
    writes that over their crontab. ``surrogateescape`` round-trips the bytes exactly,
    because `_set_crontab` encodes with the same codec and handler.
    """
    result = subprocess.run(
        ["crontab", "-l"],
        capture_output=True,
        text=True,
        errors="surrogateescape",
    )
    if result.returncode != 0:
        return ""
    return result.stdout or ""


def _set_crontab(content: str) -> bool:
    """Write content as the user crontab.

    The ``errors`` handler must match `_get_current_crontab`'s for the round trip to be
    byte-exact; see the note there.
    """
    result = subprocess.run(
        ["crontab", "-"],
        input=content,
        capture_output=True,
        text=True,
        errors="surrogateescape",
    )
    return result.returncode == 0


def add_cron_job(cron_expr: str, config_path: str, workdir: str) -> bool:
    """Add or replace a RepoRadar cron job. Returns True on success."""
    command = _cron_command(config_path, workdir)
    crontab = _get_current_crontab()

    # Remove existing RepoRadar lines
    lines = [line for line in crontab.splitlines() if CRON_MARKER not in line]

    # Add new entry
    lines.append(f"{cron_expr} {command} {CRON_MARKER}")
    new_content = "\n".join(lines) + "\n"

    return _set_crontab(new_content)


def list_cron_jobs() -> list[ScheduledTask]:
    """Parse RepoRadar entries from the current crontab."""
    crontab = _get_current_crontab()
    tasks = []
    for line in crontab.splitlines():
        if CRON_MARKER in line:
            # Strip the marker comment
            parts = line.replace(CRON_MARKER, "").strip()
            # First 5 fields are cron expression
            fields = parts.split()
            if len(fields) >= 6:
                cron_expr = " ".join(fields[:5])
                command = " ".join(fields[5:])
                tasks.append(ScheduledTask(cron_expr=cron_expr, command=command, platform="unix"))
    return tasks


def remove_cron_job() -> bool:
    """Remove all RepoRadar lines from crontab. Returns True on success."""
    crontab = _get_current_crontab()
    lines = [line for line in crontab.splitlines() if CRON_MARKER not in line]
    new_content = "\n".join(lines) + "\n" if lines else ""
    return _set_crontab(new_content)


# ── Windows (schtasks) ──────────────────────────────────────────────


def _cron_to_schtasks_args(cron_expr: str) -> list[str]:
    """Convert a subset of cron expressions to schtasks /SC arguments.

    Supports:
    - ``0 * * * *`` → HOURLY
    - ``0 9 * * *`` → DAILY at 09:00
    - ``0 9 * * 1`` → WEEKLY on Monday at 09:00

    Raises ValueError for unsupported patterns.
    """
    fields = cron_expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Expected 5 cron fields, got {len(fields)}: {cron_expr!r}")

    minute, hour, dom, month, dow = fields

    # Hourly: "0 * * * *" or "N * * * *"
    if hour == "*" and dom == "*" and month == "*" and dow == "*":
        return ["/SC", "HOURLY"]

    # Daily: "M H * * *"
    if dom == "*" and month == "*" and dow == "*":
        try:
            h = int(hour)
            m = int(minute)
        except ValueError as exc:
            raise ValueError(f"Unsupported cron expression: {cron_expr!r}") from exc
        return ["/SC", "DAILY", "/ST", f"{h:02d}:{m:02d}"]

    # Weekly: "M H * * N"
    if dom == "*" and month == "*" and dow != "*":
        try:
            h = int(hour)
            m = int(minute)
            d = int(dow)
        except ValueError as exc:
            raise ValueError(f"Unsupported cron expression: {cron_expr!r}") from exc
        day_names = {0: "SUN", 1: "MON", 2: "TUE", 3: "WED", 4: "THU", 5: "FRI", 6: "SAT"}
        day_name = day_names.get(d)
        if day_name is None:
            raise ValueError(f"Invalid day of week: {d}")
        return ["/SC", "WEEKLY", "/D", day_name, "/ST", f"{h:02d}:{m:02d}"]

    raise ValueError(f"Unsupported cron expression: {cron_expr!r}")


def add_schtask(cron_expr: str, config_path: str, workdir: str) -> bool:
    """Register a Windows scheduled task. Returns True on success."""
    command = _schtasks_command(config_path, workdir)
    if len(command) > SCHTASKS_COMMAND_LIMIT:
        logger.warning(
            "Cannot schedule: the command is %d characters long and Windows keeps only %d. "
            "Shorten the path of the repository, of the Python environment or of --config.",
            len(command),
            SCHTASKS_COMMAND_LIMIT,
        )
        return False
    if "'" in command:
        # schtasks turns it into a double quote, and the job then fails on every run.
        logger.warning(
            "Cannot schedule: Windows cannot store a path with an apostrophe: %s", command
        )
        return False
    try:
        sc_args = _cron_to_schtasks_args(cron_expr)
    except ValueError as exc:
        logger.warning("Cannot schedule: %s", exc)
        return False

    # Remove existing task first (ignore errors)
    subprocess.run(
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
        capture_output=True,
    )

    result = subprocess.run(
        # `schtasks` writes in the console codepage, which is not necessarily the one
        # `text=True` decodes with; nothing is written back, and only ASCII field labels
        # are parsed, so a mangled character is cosmetic. A decode that RAISES is not —
        # it leaves stdout unset and crashes the caller — hence `replace`.
        ["schtasks", "/Create", "/TN", TASK_NAME, "/TR", command, *sc_args, "/F"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        logger.warning("schtasks /Create failed: %s", result.stderr)
        return False
    return True


def list_schtasks() -> list[ScheduledTask]:
    """List RepoRadar scheduled tasks on Windows."""
    result = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "LIST", "/V"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        return []

    # Parse basic info from output
    command = ""
    schedule = ""
    for line in (result.stdout or "").splitlines():
        if "Task To Run:" in line:
            command = line.split(":", 1)[1].strip()
        elif "Schedule Type:" in line:
            schedule = line.split(":", 1)[1].strip()

    if command:
        return [ScheduledTask(cron_expr=schedule, command=command, platform="windows")]
    return []


def remove_schtask() -> bool:
    """Remove the RepoRadar Windows scheduled task. Returns True on success."""
    result = subprocess.run(
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return result.returncode == 0


# ── Public interface ─────────────────────────────────────────────────


def add_schedule(cron_expr: str, config_path: str, workdir: str) -> bool:
    """Schedule `rr update` and `rr digest` in *workdir*, auto-detecting the platform."""
    try:
        if _detect_platform() == "windows":
            return add_schtask(cron_expr, config_path, workdir)
        return add_cron_job(cron_expr, config_path, workdir)
    except FileNotFoundError as exc:
        # Also what a machine without `crontab` or `schtasks` raises.
        logger.warning("Cannot schedule: %s", exc)
        return False


def list_schedules() -> list[ScheduledTask]:
    """List registered schedules for the current platform."""
    if _detect_platform() == "windows":
        return list_schtasks()
    return list_cron_jobs()


def remove_schedule() -> bool:
    """Remove the schedule for the current platform."""
    if _detect_platform() == "windows":
        return remove_schtask()
    return remove_cron_job()
