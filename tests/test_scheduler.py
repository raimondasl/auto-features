"""Tests for reporadar.scheduler."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from reporadar.scheduler import (
    CRON_MARKER,
    SCHTASKS_COMMAND_LIMIT,
    _cron_command,
    _cron_to_schtasks_args,
    _rr_executable,
    _schtasks_command,
    add_cron_job,
    add_schedule,
    add_schtask,
    list_cron_jobs,
    list_schedules,
    list_schtasks,
    remove_cron_job,
    remove_schedule,
    remove_schtask,
)

RR = "rr.exe" if sys.platform == "win32" else "rr"


@pytest.fixture(autouse=True)
def _rr_is_on_path(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Nothing is scheduled without an `rr`, and these tests must neither need an installed one
    nor run it, so this Python has none beside it."""
    rr = tmp_path_factory.mktemp("bin") / RR
    rr.touch(mode=0o755)
    monkeypatch.setenv("PATH", f"{rr.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sys, "executable", str(tmp_path_factory.mktemp("env") / "python"))


class TestCronToSchtasksArgs:
    def test_daily(self) -> None:
        args = _cron_to_schtasks_args("0 9 * * *")
        assert args == ["/SC", "DAILY", "/ST", "09:00"]

    def test_daily_with_minutes(self) -> None:
        args = _cron_to_schtasks_args("30 14 * * *")
        assert args == ["/SC", "DAILY", "/ST", "14:30"]

    def test_weekly_monday(self) -> None:
        args = _cron_to_schtasks_args("0 9 * * 1")
        assert args == ["/SC", "WEEKLY", "/D", "MON", "/ST", "09:00"]

    def test_weekly_friday(self) -> None:
        args = _cron_to_schtasks_args("0 17 * * 5")
        assert args == ["/SC", "WEEKLY", "/D", "FRI", "/ST", "17:00"]

    def test_hourly(self) -> None:
        args = _cron_to_schtasks_args("0 * * * *")
        assert args == ["/SC", "HOURLY"]

    def test_invalid_not_enough_fields(self) -> None:
        with pytest.raises(ValueError, match="Expected 5 cron fields"):
            _cron_to_schtasks_args("0 9 *")

    def test_unsupported_complex_pattern(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            _cron_to_schtasks_args("0 9 1 * *")  # specific day-of-month

    def test_invalid_day_of_week(self) -> None:
        with pytest.raises(ValueError, match="Invalid day"):
            _cron_to_schtasks_args("0 9 * * 8")


class TestWhichRrIsScheduled:
    """`rr` is also the name of a debugger. Started by its path, with the debugger on PATH,
    RepoRadar scheduled the debugger and said that all was well."""

    @staticmethod
    def _plant(directory: Path) -> Path:
        directory.mkdir()
        (directory / RR).touch(mode=0o755)
        return directory / RR

    def test_the_running_one(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        running, beside = self._plant(tmp_path / "running"), self._plant(tmp_path / "beside")
        monkeypatch.setattr(sys, "executable", str(beside.with_name("python")))
        monkeypatch.chdir(tmp_path)
        # As typed, and without the `.exe` that pip's launcher on Windows takes off.
        for argv0 in (str(running), os.path.join("running", "rr")):
            monkeypatch.setattr(sys, "argv", [argv0, "schedule"])
            assert _rr_executable() == str(running)

    def test_then_the_one_beside_this_python_and_then_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Started some other way, its first argument names a different program."""
        self._plant(tmp_path / "other")
        monkeypatch.setattr(sys, "argv", [str(tmp_path / "other" / "pytest")])
        on_path = _rr_executable()
        assert Path(on_path).parent == Path(os.environ["PATH"].split(os.pathsep)[0])
        beside = self._plant(tmp_path / "beside")
        monkeypatch.setattr(sys, "executable", str(beside.with_name("python")))
        assert _rr_executable() == str(beside)


class TestTheScheduledCommand:
    """The job must start in the repository, because `repo_path: .` means the directory it
    starts in. cron starts in the home directory, so the job profiled that and sent its words to
    arXiv. Task Scheduler starts a program and not a shell, so `rr update` was handed `&&`."""

    @staticmethod
    def _run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str
    ) -> tuple[Path, list[str]]:
        """Run the command as the scheduler would, with a stand-in `rr` that logs its calls."""
        windows = sys.platform == "win32"
        # No apostrophe on Windows: schtasks cannot store one, and the job is refused.
        repo = tmp_path / ("my repo & co 100% own" if windows else "my repo & co's 100% own")
        bin_dir = tmp_path / "bin dir"
        elsewhere = tmp_path / "home"
        for directory in (repo, bin_dir, elsewhere):
            directory.mkdir()
        log = tmp_path / "log.txt"
        if windows:
            (bin_dir / "rr.cmd").write_text(
                f'@echo off\necho "%CD%" %* >> "{log}"\n', encoding="utf-8"
            )
        else:
            (bin_dir / "rr").write_text(
                f'#!/bin/sh\necho "\\"$PWD\\"" "$@" >> \'{log}\'\n', encoding="utf-8"
            )
            (bin_dir / "rr").chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
        config_path = str(repo / config)
        if windows:
            command: str | list[str] = _schtasks_command(config_path, str(repo))
        else:
            # cron itself turns \\% into % before it hands the line to the shell.
            unescaped = _cron_command(config_path, str(repo)).replace(r"\%", "%")
            command = ["/bin/sh", "-c", f"{unescaped} {CRON_MARKER}"]
        done = subprocess.run(command, cwd=elsewhere, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return repo, [line.rstrip() for line in log.read_text(encoding="utf-8").splitlines()]

    def test_it_runs_both_steps_in_the_repository(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, calls = self._run(tmp_path, monkeypatch, ".reporadar.yml")
        assert calls == [f'"{repo}" update', f'"{repo}" digest']

    def test_another_config_file_is_passed_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo, calls = self._run(tmp_path, monkeypatch, "other.yml")
        given = [call.split(" --config ")[1].strip('"') for call in calls]
        assert given == [str(repo / "other.yml")] * 2

    def test_cron_is_not_given_a_bare_percent_sign(self) -> None:
        """cron ends the command there, even inside quotes."""
        command = _cron_command("/a/100%/other.yml", "/a/100%")
        assert "%" in command and "%" not in command.replace(r"\%", "")

    @patch("reporadar.scheduler.subprocess.run")
    def test_a_command_windows_would_refuse_is_reported(
        self, mock_run: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        workdir = "C:\\" + "x" * SCHTASKS_COMMAND_LIMIT
        assert add_schtask("0 9 * * *", workdir + "\\.reporadar.yml", workdir) is False
        mock_run.assert_not_called()  # in particular, the old task is not deleted
        assert "Shorten the path" in caplog.text

    @patch("reporadar.scheduler.subprocess.run")
    def test_a_path_windows_would_garble_is_reported(
        self,
        mock_run: MagicMock,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """schtasks turns the apostrophe into a double quote and reports success."""
        monkeypatch.setattr("reporadar.scheduler._rr_executable", lambda: r"C:\bin\rr.exe")
        assert add_schtask("0 9 * * *", "C:\\o'b\\.reporadar.yml", "C:\\o'b") is False
        mock_run.assert_not_called()
        assert "apostrophe" in caplog.text

    def test_the_crontab_gets_the_cron_command(self) -> None:
        with (
            patch("reporadar.scheduler._detect_platform", return_value="unix"),
            patch("reporadar.scheduler._get_current_crontab", return_value=""),
            patch("reporadar.scheduler._set_crontab", return_value=True) as written,
        ):
            assert add_schedule("0 9 * * 1", "/repo/other.yml", "/repo") is True
        command = _cron_command("/repo/other.yml", "/repo")
        written.assert_called_once_with(f"0 9 * * 1 {command} {CRON_MARKER}\n")

    def test_task_scheduler_gets_the_cmd_command(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Spelled out, because CI runs on Linux and cannot try it. `/d` is for another drive."""
        monkeypatch.setattr("reporadar.scheduler._rr_executable", lambda: r"C:\v e\rr.exe")
        with (
            patch("reporadar.scheduler._detect_platform", return_value="windows"),
            patch("reporadar.scheduler.subprocess.run") as run,
        ):
            run.return_value = subprocess.CompletedProcess(args="schtasks", returncode=0)
            assert add_schedule("0 9 * * 1", r"D:\r\other.yml", r"D:\r") is True
        created = run.call_args.args[0]
        assert created[created.index("/TR") + 1] == (
            r'cmd /s /c "cd /d "D:\r" && "C:\v e\rr.exe" update --config "D:\r\other.yml"'
            r' && "C:\v e\rr.exe" digest --config "D:\r\other.yml""'
        )


class TestCronJobs:
    @patch("reporadar.scheduler._set_crontab", return_value=True)
    @patch("reporadar.scheduler._get_current_crontab", return_value="")
    def test_add_to_empty_crontab(self, mock_get: MagicMock, mock_set: MagicMock) -> None:
        result = add_cron_job("0 9 * * 1", "/path/config.yml", "/path")
        assert result is True
        written = mock_set.call_args[0][0]
        assert CRON_MARKER in written
        assert "0 9 * * 1" in written

    @patch("reporadar.scheduler._set_crontab", return_value=True)
    @patch(
        "reporadar.scheduler._get_current_crontab",
        return_value=f"0 8 * * * old_cmd {CRON_MARKER}\n",
    )
    def test_replace_existing(self, mock_get: MagicMock, mock_set: MagicMock) -> None:
        result = add_cron_job("0 9 * * 1", "/path/config.yml", "/path")
        assert result is True
        written = mock_set.call_args[0][0]
        assert "old_cmd" not in written
        assert "0 9 * * 1" in written

    @patch(
        "reporadar.scheduler._get_current_crontab",
        return_value=f"0 9 * * 1 rr update {CRON_MARKER}\n",
    )
    def test_list(self, mock_get: MagicMock) -> None:
        tasks = list_cron_jobs()
        assert len(tasks) == 1
        assert tasks[0].cron_expr == "0 9 * * 1"
        assert tasks[0].platform == "unix"

    @patch("reporadar.scheduler._get_current_crontab", return_value="")
    def test_list_empty(self, mock_get: MagicMock) -> None:
        tasks = list_cron_jobs()
        assert tasks == []

    @patch("reporadar.scheduler._set_crontab", return_value=True)
    @patch(
        "reporadar.scheduler._get_current_crontab",
        return_value=f"0 9 * * 1 rr cmd {CRON_MARKER}\nother_job\n",
    )
    def test_remove(self, mock_get: MagicMock, mock_set: MagicMock) -> None:
        result = remove_cron_job()
        assert result is True
        written = mock_set.call_args[0][0]
        assert CRON_MARKER not in written
        assert "other_job" in written


class TestSchtasks:
    @pytest.fixture(autouse=True)
    def _a_short_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A long user name in the temporary directory would make the command too long."""
        monkeypatch.setattr("reporadar.scheduler._rr_executable", lambda: r"C:\bin\rr.exe")

    @patch("reporadar.scheduler.subprocess.run")
    def test_add(self, mock_run: MagicMock) -> None:
        # First call: delete existing (success), second call: create
        mock_run.return_value = subprocess.CompletedProcess(args="schtasks", returncode=0)
        result = add_schtask("0 9 * * *", "/path/config.yml", "/path")
        assert result is True
        assert mock_run.call_count == 2  # delete + create

    @patch("reporadar.scheduler.subprocess.run")
    def test_add_create_failure(self, mock_run: MagicMock) -> None:
        # Delete succeeds, create fails
        mock_run.side_effect = [
            subprocess.CompletedProcess(args="del", returncode=0),
            subprocess.CompletedProcess(args="create", returncode=1, stderr="fail"),
        ]
        result = add_schtask("0 9 * * *", "/path/config.yml", "/path")
        assert result is False

    @patch("reporadar.scheduler.subprocess.run")
    def test_add_unsupported_cron(self, mock_run: MagicMock) -> None:
        result = add_schtask("0 9 1 * *", "/path/config.yml", "/path")
        assert result is False
        mock_run.assert_not_called()

    @patch("reporadar.scheduler.subprocess.run")
    def test_list(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args="query",
            returncode=0,
            stdout="Task To Run: rr update\nSchedule Type: Daily\n",
        )
        tasks = list_schtasks()
        assert len(tasks) == 1
        assert tasks[0].command == "rr update"
        assert tasks[0].platform == "windows"

    @patch("reporadar.scheduler.subprocess.run")
    def test_list_not_found(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(args="query", returncode=1, stdout="")
        tasks = list_schtasks()
        assert tasks == []

    @patch("reporadar.scheduler.subprocess.run")
    def test_remove_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(args="del", returncode=0)
        assert remove_schtask() is True

    @patch("reporadar.scheduler.subprocess.run")
    def test_remove_not_found(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(args="del", returncode=1)
        assert remove_schtask() is False


class TestPublicInterface:
    @patch("reporadar.scheduler._detect_platform", return_value="unix")
    @patch("reporadar.scheduler.add_cron_job", return_value=True)
    def test_add_schedule_unix(self, mock_add: MagicMock, mock_plat: MagicMock) -> None:
        result = add_schedule("0 9 * * 1", "/path/config.yml", "/path")
        assert result is True
        mock_add.assert_called_once()

    @patch("reporadar.scheduler._detect_platform", return_value="windows")
    @patch("reporadar.scheduler.add_schtask", return_value=True)
    def test_add_schedule_windows(self, mock_add: MagicMock, mock_plat: MagicMock) -> None:
        result = add_schedule("0 9 * * *", "/path/config.yml", "/path")
        assert result is True
        mock_add.assert_called_once()

    @patch("reporadar.scheduler._detect_platform", return_value="unix")
    @patch("reporadar.scheduler.list_cron_jobs", return_value=[])
    def test_list_schedules_unix(self, mock_list: MagicMock, mock_plat: MagicMock) -> None:
        result = list_schedules()
        assert result == []
        mock_list.assert_called_once()

    @patch("reporadar.scheduler._detect_platform", return_value="windows")
    @patch("reporadar.scheduler.list_schtasks", return_value=[])
    def test_list_schedules_windows(self, mock_list: MagicMock, mock_plat: MagicMock) -> None:
        result = list_schedules()
        assert result == []
        mock_list.assert_called_once()

    @patch("reporadar.scheduler._detect_platform", return_value="unix")
    @patch("reporadar.scheduler.remove_cron_job", return_value=True)
    def test_remove_schedule_unix(self, mock_rm: MagicMock, mock_plat: MagicMock) -> None:
        assert remove_schedule() is True
        mock_rm.assert_called_once()

    @patch("reporadar.scheduler._detect_platform", return_value="windows")
    @patch("reporadar.scheduler.remove_schtask", return_value=True)
    def test_remove_schedule_windows(self, mock_rm: MagicMock, mock_plat: MagicMock) -> None:
        assert remove_schedule() is True
        mock_rm.assert_called_once()
