# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Functions of install.sh and check_on_mac.sh.  What only macOS has is replaced, so they don't show that the scripts work on a Mac."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stitchwell import app

MAC = Path(app.__file__).parent / "mac"
BUNDLE_ID = "io.github.josiahhigley.stitchwell"
# A program which doesn't go on, and which explains itself like the app
HANGS = """
import faulthandler, signal, time
faulthandler.register(signal.SIGUSR2)
def waits_for_ever():
    print("started", flush=True)
    time.sleep(60)
waits_for_ever()
"""

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="needs bash")


def run(script: str, commands: str, home: Path) -> "subprocess.CompletedProcess[str]":
    """Run commands with the functions of a script."""
    functions = (MAC / script).read_text().rsplit('\nmain "$@"', 1)[0]
    (home / "run.sh").write_text(f"{functions}\n{commands}\n")
    return subprocess.run(["bash", str(home / "run.sh")], env={"HOME": str(home), "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHON": sys.executable},
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)


# ---- install.sh ----

INSTALLING = f"""
mkdir -p "$WORK/new/Stitchwell.app/Contents/Resources/check" "$HOME/apps/Stitchwell.app/Contents" "$LOG_FOLDER" "$WORK/lock"
touch "$LOG" "$WORK/new/Stitchwell.app/Contents/Resources/check/check_on_mac.sh"
echo "{BUNDLE_ID} new" >"$WORK/new/Stitchwell.app/Contents/Info.plist"
echo "{BUNDLE_ID} old" >"$HOME/apps/Stitchwell.app/Contents/Info.plist"
locked=yes
trap finish EXIT
stop_on_signals
moves=0
"""
REPLACE = 'put_in_place "$WORK/new/Stitchwell.app" "$HOME/apps/Stitchwell.app"'


def installed(home: Path) -> str:
    path = home / "apps/Stitchwell.app/Contents/Info.plist"
    return path.read_text().split()[1] if path.exists() else "nothing"


def work_folder(home: Path) -> Path:
    return home / "Library/Caches/Stitchwell-install"


def test_the_new_app_takes_the_place_of_the_old_one(tmp_path: Path) -> None:
    result = run("install.sh", INSTALLING + REPLACE, tmp_path)
    assert result.returncode == 0, result.stderr
    assert installed(tmp_path) == "new"
    assert not list(work_folder(tmp_path).iterdir())


def test_closing_the_window_does_not_stop_the_replacement(tmp_path: Path) -> None:
    slow_move = 'mv() { moves=$((moves + 1)); [ "$moves" != 2 ] || { kill -HUP $$; sleep 0.1; }; command mv "$@"; }\n'
    result = run("install.sh", INSTALLING + slow_move + REPLACE, tmp_path)
    assert result.returncode == 0, result.stderr
    assert installed(tmp_path) == "new"


def test_the_old_app_comes_back_if_the_new_one_can_not_be_copied(tmp_path: Path) -> None:
    half_a_copy = 'mv() { moves=$((moves + 1)); [ "$moves" != 2 ] || { mkdir "$2"; touch "$2/half"; return 1; }; command mv "$@"; }\n'
    result = run("install.sh", INSTALLING + half_a_copy + REPLACE, tmp_path)
    assert result.returncode == 1
    assert installed(tmp_path) == "old"
    assert not (tmp_path / "apps/Stitchwell.app/half").exists()
    assert "Nothing on this Mac was changed" in result.stderr


def test_the_old_app_is_never_deleted(tmp_path: Path) -> None:
    broken_disk = 'mv() { moves=$((moves + 1)); [ "$moves" = 1 ] || [ "$moves" -gt 3 ] || return 1; command mv "$@"; }\n'
    result = run("install.sh", INSTALLING + broken_disk + REPLACE, tmp_path)
    old = work_folder(tmp_path) / "old.app"
    assert result.returncode == 1
    assert installed(tmp_path) == "nothing"
    assert "old" in (old / "Contents/Info.plist").read_text()
    assert str(old) in result.stderr
    assert "Nothing on this Mac was changed" not in result.stderr


def test_an_app_which_fails_is_kept_for_the_check(tmp_path: Path) -> None:
    result = run("install.sh", INSTALLING + 'die "The new version did not pass its self-test."', tmp_path)
    failed = work_folder(tmp_path) / "failed.app"
    assert result.returncode == 1
    assert installed(tmp_path) == "old"
    assert [path.name for path in work_folder(tmp_path).iterdir()] == ["failed.app"]
    assert str(failed / "Contents/Resources/check/check_on_mac.sh") in result.stderr
    # check_on_mac.sh looks for it at the same place
    assert run("check_on_mac.sh", "find_app", tmp_path).stdout == str(failed)


@pytest.mark.parametrize("lock, running", [
    ('echo $$ >"$WORK/lock/pid"; start_time $$ >"$WORK/lock/started"', True),
    # Another program has got the number after a restart
    ('echo $$ >"$WORK/lock/pid"; echo "Mon Jan  1 10:00:00 2024" >"$WORK/lock/started"', False),
    ('echo 99999999 >"$WORK/lock/pid"; start_time $$ >"$WORK/lock/started"', False),
    ('echo $$ >"$WORK/lock/pid"', False),
    ("", False)])
def test_lock(tmp_path: Path, lock: str, running: bool) -> None:
    result = run("install.sh", f'mkdir -p "$WORK/lock"\n{lock}\nif is_installing; then echo yes; else echo no; fi', tmp_path)
    assert result.stdout.strip() == ("yes" if running else "no"), result.stderr


START = """
mkdir -p "$LOG_FOLDER" "$WORK/new"
echo "INFO stitchwell: Ready after 2.0 seconds" >"$LOG_FOLDER/stitchwell.log"
echo "ERROR stitchwell: The app can't start" >>"$LOG_FOLDER/stitchwell.log"
pgrep() { echo 99999999; }
sample() { echo "main thread" >"$4"; }
START_SECONDS=1
"""


def test_the_installer_notices_whether_the_app_starts(tmp_path: Path) -> None:
    def start(line: str) -> str:
        open_app = f'open() {{ echo "{line}" >>"$LOG_FOLDER/stitchwell.log"; }}\n'
        result = run("install.sh", START + open_app + "start_app /Apps/Stitchwell.app", tmp_path)
        assert result.returncode == 0, result.stderr
        return result.stdout

    log = tmp_path / "Library/Logs/Stitchwell/install.log"
    assert "does not start properly" not in start("INFO stitchwell: Ready after 3.1 seconds")
    assert "/Apps/Stitchwell.app/Contents/Resources/check/check_on_mac.sh" in start("ERROR stitchwell: The app can't start")
    assert "hangs" not in log.read_text()
    assert "does not start properly" in start("INFO stitchwell: Stitchwell starts")
    assert "Process 99999999 hangs" in log.read_text() and "main thread" in log.read_text()


def test_the_words_which_the_installer_looks_for() -> None:
    source = Path(app.__file__).read_text()
    script = (MAC / "install.sh").read_text()
    for words in ("Ready after", "The app can't start"):
        assert f'times_logged "{words}"' in script
        assert f'("{words}' in source


# ---- check_on_mac.sh ----

CHECKING = """
WORK="$HOME/work" SECOND_APP="$HOME/work/second-app"
mkdir "$WORK"
only=
"""


def test_the_report_says_where_a_part_hangs(tmp_path: Path) -> None:
    (tmp_path / "hangs.py").write_text(HANGS)
    result = run("check_on_mac.sh", CHECKING + """
        sample() { echo "Call graph of $1" >"$4"; }
        pgrep() { [ "$1 $3" = "-g -x" ] && command pgrep -g "$2" -f hangs.py; }
        check_window() { echo "before"; "$PYTHON" "$HOME/hangs.py"; echo "after"; }
        part window 2 6000 "The window" check_window
        cat "$WORK/results.txt" "$WORK/details.txt" """, tmp_path)
    assert "RESULT PROBLEM  This took more than 2 seconds and was stopped: check_window" in result.stdout, result.stderr
    assert "before\nstarted" in result.stdout and "after" not in result.stdout
    assert "Call graph of " in result.stdout
    assert "in waits_for_ever" in result.stdout


def test_the_report_has_no_name_of_the_user(tmp_path: Path) -> None:
    text = "drwxr-xr-x@ 3 emma.s emma.s  96 /Applications/Stitchwell.app\n/Users/emma/Library (msdos, mounted by emma.s)\nemma.sew Emma-test.pes\n"
    result = run("check_on_mac.sh", f"WORK=/tmp/work HOME=/Users/emma\nid() {{ echo emma.s; }}\nprintf '%s' '{text}' | anonymous", tmp_path)
    assert result.stdout == ("drwxr-xr-x@ 3 (user) (user)  96 /Applications/Stitchwell.app\n~/Library (msdos, mounted by (user))\n"
                             "emma.sew Emma-test.pes\n")


def test_the_check_works_without_an_app(tmp_path: Path) -> None:
    logs = tmp_path / "Library/Logs/Stitchwell"
    logs.mkdir(parents=True)
    (logs / "install.log").write_text("".join(f"line {number}\n" for number in range(80)))
    result = run("check_on_mac.sh", """
        uname() { echo Darwin; }
        find_app() { :; }
        find_checks() { :; }
        main --to "$HOME/results" """, tmp_path)
    report = (tmp_path / "results/stitchwell-report.txt").read_text()
    assert result.returncode == 1, result.stderr
    assert "PROBLEM  Stitchwell is not installed" in report
    assert "This Mac" in report and "line 0\n" in report and "line 79\n" in report
