# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Functions of install.sh and check_on_mac.sh.  What only macOS has is replaced, so they don't show that the scripts work on a Mac."""

import hashlib
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from stitchwell import app
from stitchwell.mac import assemble, check_on_mac, join_launcher

MAC = Path(app.__file__).parent / "mac"
BUNDLE_ID = "io.github.josiahhigley.stitchwell"
# Macs have bash 3.2.  With its path in here the tests use one on other systems, too
BASH = os.environ.get("STITCHWELL_TEST_BASH", "bash")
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
    return subprocess.run([BASH, str(home / "run.sh")], env={"HOME": str(home), "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHON": sys.executable},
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
    assert "NOT INSTALLED: The app could not be copied" in result.stderr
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


def test_an_old_app_which_can_not_be_deleted_is_no_failure(tmp_path: Path) -> None:
    keep = 'rm() { [ "$2" != "$WORK/old.app" ] || [ ! -e "$2" ] || { echo "rm: Operation not permitted" >&2; return 1; }; command rm "$@"; }\n'
    result = run("install.sh", INSTALLING + keep + REPLACE, tmp_path)
    assert result.returncode == 0 and not result.stderr
    assert installed(tmp_path) == "new"


DF_TITLE = "Filesystem 1024-blocks Used Available Capacity Mounted on"


@pytest.mark.parametrize("answer, free", [
    ("/dev/disk3s5 971350180 412345678 512345678 45% /System/Volumes/Data", "512345"),
    ("/dev/disk7s1 971350180 412345678 2345678 99% /Volumes/My Disk 100% full", "2345"),
    ("map auto_home 0 0 0 100% /System/Volumes/Data/home", "0"),
    ("//emma@server/My Home 971350180 412345678 512345678 45% /Network/Home", "512345"),
    ("something else", "")])
def test_free_space(tmp_path: Path, answer: str, free: str) -> None:
    result = run("install.sh", f"df() {{ printf '%s\\n' '{DF_TITLE}' '{answer}'; }}\nfree_megabytes", tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == free, result.stderr


@pytest.mark.parametrize("answer, stops", [("/dev/disk3s5 900 800 1000000 45% /", True), ("something else", False)])
def test_only_a_full_disk_stops_the_installation(tmp_path: Path, answer: str, stops: bool) -> None:
    result = run("install.sh", INSTALLING + f"""
        df() {{ printf '%s\\n' '{DF_TITLE}' '{answer}'; }}
        uname() {{ [ "$1" = -m ] && echo arm64 || echo Darwin; }}
        sw_vers() {{ echo 26.4; }}
        id() {{ echo 501; }}
        check_mac; echo "goes on" """, tmp_path)
    assert ("There are only 1000 MB free" in result.stderr) == stops
    assert ("goes on" in result.stdout) != stops, result.stderr


@pytest.mark.parametrize("missing", ["", "shasum"])
def test_checksums(tmp_path: Path, missing: str) -> None:
    (tmp_path / "file").write_bytes(b"Emma")
    without = f"{missing}() {{ return 1; }}\n" if missing else ""
    result = run("install.sh", without + 'sha256 "$HOME/file"', tmp_path)
    assert result.stdout.strip() == hashlib.sha256(b"Emma").hexdigest(), result.stderr


def test_an_app_which_fails_is_kept_for_the_check(tmp_path: Path) -> None:
    result = run("install.sh", INSTALLING + 'die "The new version did not pass its self-test."', tmp_path)
    failed = work_folder(tmp_path) / "failed.app"
    assert result.returncode == 1
    assert installed(tmp_path) == "old"
    assert [path.name for path in work_folder(tmp_path).iterdir()] == ["failed.app"]
    assert str(failed / "Contents/Resources/check/check_on_mac.sh") in result.stderr
    # check_on_mac.sh looks for it at the same place
    assert run("check_on_mac.sh", "find_app", tmp_path).stdout == str(failed)


@pytest.mark.parametrize("commands, reason", [
    # die() in another process
    ('job_="$(die "This Mac can not reach GitHub.")"', "This Mac can not reach GitHub."),
    # Before there is a log, or when nothing can be written into it
    ('LOG=/dev/full; die "There is another program."', "There is another program."),
    ('df() { printf "Filesystem\\n/dev/disk3s1 900 900 0 100%% /\\n"; }; die "Python could not be unpacked."',
     "The disk of this Mac is full. Please empty the Trash or delete something big."),
    ("false", "Something unexpected went wrong, see above."),
    ("kill -INT $$; sleep 1", "It was stopped.")])
def test_the_last_lines_say_what_happened_and_what_to_do(tmp_path: Path, commands: str, reason: str) -> None:
    result = run("install.sh", INSTALLING + "rm -rf \"$WORK/new\"\n" + commands, tmp_path)
    assert result.returncode not in (0, 3)
    last = result.stderr[result.stderr.rindex("NOT INSTALLED"):].splitlines()
    assert last[0] == f"NOT INSTALLED: {reason}"
    assert last[1].startswith("Nothing on this Mac was changed")
    assert last[2].startswith("What to do next: ") and "paste the same line again" in last[2]
    assert last[-2].strip() in (str(tmp_path / "Library/Logs/Stitchwell/install.log"), "/dev/full")


# GitHub, with one branch which has the app
COMMIT = "0123456789abcdef0123456789abcdef01234567"
BRANCHES = "\\n".join(["001e# service=git-upload-pack", f"00000100{'f' * 40} HEAD\\0side-band-64k", f"0040{'e' * 40} refs/heads/claude/level-up-2",
                       f"003e{COMMIT} refs/heads/claude/level-up", "0000"])
GITHUB = f"""
check_mac() {{ architecture=arm64; }}
codesign() {{ [ -z "$DAMAGED" ]; }}
xattr() {{ :; }}
pgrep() {{ return 1; }}
curl() {{
    local last file="" previous=""
    for last in "$@"; do [ "$previous" != --output ] || file="$last"; previous="$last"; done
    echo "$last" >>"$HOME/requests.txt"
    case "$last" in
        */main/*) return 22 ;;
        */claude/level-up/stitchwell/mac/Info.plist) ;;
        */info/refs*) printf '{BRANCHES}' >"$file" ;;
        *) return 22 ;;
    esac
}}
open() {{ echo "Ready after 1 seconds" >>"$LOG_FOLDER/stitchwell.log"; }}
"""


def install_again(home: Path, commit: str = COMMIT, processor: str = "arm64", damaged: str = "",
                  options: str = "") -> "subprocess.CompletedProcess[str]":
    contents = home / "Applications/Stitchwell.app/Contents"
    contents.mkdir(parents=True)
    info = {"CFBundleIdentifier": BUNDLE_ID, "StitchwellCommit": commit, "StitchwellProcessor": processor}
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    return run("install.sh", f'DAMAGED={damaged}\n{GITHUB}\nmain --to "$HOME/Applications" {options}', home)


def everything_in(folder: Path) -> List[Tuple[str, int, bytes]]:
    return [(str(path), path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else b"") for path in sorted(folder.rglob("*"))]


def test_the_newest_version_is_not_installed_again(tmp_path: Path) -> None:
    projects = tmp_path / "Library/Application Support/Stitchwell/projects"
    projects.mkdir(parents=True)
    (projects / "emma.json").write_text("{}")
    before = everything_in(projects.parent)
    result = install_again(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "DONE: The newest version is already in" in result.stdout and "Its window is open." in result.stdout
    requests = (tmp_path / "requests.txt").read_text().splitlines()
    assert len(requests) == 3 and not [request for request in requests if "codeload" in request]
    assert everything_in(projects.parent) == before
    assert not list(work_folder(tmp_path).iterdir())


@pytest.mark.parametrize("version", [{"commit": "e" * 40}, {"commit": ""}, {"processor": "x86_64"}, {"damaged": "yes"}, {"options": "--again"}])
def test_everything_else_is_installed(tmp_path: Path, version: Dict[str, str]) -> None:
    result = install_again(tmp_path, **version)
    assert (tmp_path / "requests.txt").read_text().splitlines()[-1] == f"https://codeload.github.com/josiahhigley/inkstitch/tar.gz/{COMMIT}"
    # which the GitHub of this test doesn't have
    assert result.returncode == 1 and "NOT INSTALLED: codeload.github.com did not have a file" in result.stderr


def test_an_app_which_does_not_open_is_no_success(tmp_path: Path) -> None:
    (tmp_path / "Library/Logs/Stitchwell").mkdir(parents=True)
    result = run("install.sh", """
        trap finish EXIT
        open() { echo "ERROR stitchwell: The app can't start" >>"$LOG_FOLDER/stitchwell.log"; }
        conclude /Apps/Stitchwell.app "Stitchwell is in /Apps." yes""", tmp_path)
    assert result.returncode == 3
    assert "INSTALLED, BUT ITS WINDOW DOES NOT OPEN" in result.stdout and "NOT INSTALLED" not in result.stderr
    assert result.stdout.strip().endswith('bash "/Apps/Stitchwell.app/Contents/Resources/check/check_on_mac.sh"')


def test_who_stops_waiting_for_the_window_hears_that_the_app_is_installed(tmp_path: Path) -> None:
    (tmp_path / "Library/Logs/Stitchwell").mkdir(parents=True)
    result = run("install.sh", """
        trap finish EXIT
        stop_on_signals
        open() { kill -INT $$; }
        conclude /Apps/Stitchwell.app "Stitchwell is in /Apps." yes""", tmp_path)
    assert result.returncode == 3
    assert "\nINSTALLED: /Apps/Stitchwell.app\n" in result.stderr and "NOT INSTALLED" not in result.stderr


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
    def start(line: str) -> bool:
        open_app = f'open() {{ echo "{line}" >>"$LOG_FOLDER/stitchwell.log"; }}\n'
        result = run("install.sh", START + open_app + "if start_app /Apps/Stitchwell.app; then echo started; else echo failed; fi", tmp_path)
        assert result.returncode == 0, result.stderr
        return result.stdout.endswith("started\n")

    log = tmp_path / "Library/Logs/Stitchwell/install.log"
    assert start("INFO stitchwell: Ready after 3.1 seconds")
    assert not start("ERROR stitchwell: The app can't start")
    assert "hangs" not in log.read_text()
    assert not start("INFO stitchwell: Stitchwell starts")
    assert "Process 99999999 hangs" in log.read_text() and "main thread" in log.read_text()


def test_the_words_which_the_installer_looks_for() -> None:
    source = Path(app.__file__).read_text()
    script = (MAC / "install.sh").read_text()
    for words in ("Ready after", "The app can't start"):
        assert f'times_logged "{words}"' in script
        assert f'("{words}' in source


def test_the_names_of_variables_end_before_other_letters() -> None:
    """bash 3.2, which every Mac has, takes quotation marks like ” for a part of the name in front of them."""
    for script in MAC.glob("*.sh"):
        assert not re.findall(r"\$\w+[^\x00-\x7f]", script.read_text(), re.ASCII), script.name


def test_the_app_can_be_put_together_behind_a_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """For example when the home folder has moved to another disk"""
    for name in assemble.SOURCE:
        (tmp_path / "source" / name).mkdir(parents=True)
    (tmp_path / "source/stitchwell/__init__.py").write_text('__version__ = "1.2.3"\n')
    library = tmp_path / "python/lib/python3.12"
    (library / "site-packages").mkdir(parents=True)
    (library / "code.py").write_text("")
    (library / "link.py").symlink_to("code.py")
    (tmp_path / "downloads-arm64.txt").write_text("# sha size url\n0 0 https://example.com/python.tar.gz\n")
    with tarfile.open(tmp_path / "fonts.tar.gz", "w:gz"):
        pass
    monkeypatch.setattr(assemble, "needed_fonts", lambda _source: set())
    (tmp_path / "other disk").mkdir()
    (tmp_path / "home").symlink_to(tmp_path / "other disk")
    monkeypatch.setattr(sys, "argv", ["assemble.py", "--app", str(tmp_path / "home/Stitchwell.app"), "--source", str(tmp_path / "source"),
                                      "--python", str(tmp_path / "python"), "--list", str(tmp_path / "downloads-arm64.txt"),
                                      "--downloads", str(tmp_path), "--fonts", str(tmp_path / "fonts.tar.gz")])
    assemble.main()
    app_folder = tmp_path / "other disk/Stitchwell.app/Contents"
    assert (app_folder / "Resources/app/VERSION").read_text() == "Stitchwell 1.2.3\n"
    assert (app_folder / "Resources/python/lib/python3.12/link.py").is_symlink()


def test_signing_removes_the_old_signature_of_the_launcher(tmp_path: Path) -> None:
    """macOS 27 refuses a universal program whose arm64 half is signed and whose Intel half is not."""
    result = run("install.sh", """
        mkdir -p "$HOME/Stitchwell.app/Contents/MacOS" "$LOG_FOLDER"
        touch "$LOG" "$HOME/Stitchwell.app/Contents/MacOS/Stitchwell"
        codesign() { echo "$*" >>"$HOME/codesign.txt"; }
        xattr() { :; }
        sign "$HOME/Stitchwell.app" """, tmp_path)
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "codesign.txt").read_text().splitlines()
    remove = next(index for index, line in enumerate(lines) if "--remove-signature" in line and line.endswith("Contents/MacOS/Stitchwell"))
    signed = next(index for index, line in enumerate(lines) if "--sign" in line)
    assert remove < signed


def _signature_commands(program: bytes) -> List[int]:
    """How many LC_CODE_SIGNATURE commands each slice of a Mach-O file has."""
    magic = int.from_bytes(program[:4], "big")
    if magic == join_launcher.FAT_MAGIC:
        count = int.from_bytes(program[4:8], "big")
        found = []
        for index in range(count):
            _cpu, _sub, offset, size, _align = join_launcher.struct.unpack_from(">IIIII", program, 8 + index * 20)
            found += _signature_commands(program[offset:offset + size])
        return found
    ncmds = int.from_bytes(program[16:20], "little")
    sizeofcmds = int.from_bytes(program[20:24], "little")
    offset, signatures = 32, 0
    for _ in range(ncmds):
        command, size = join_launcher.struct.unpack_from("<II", program, offset)
        signatures += command == join_launcher.LC_CODE_SIGNATURE
        offset += size
    assert offset == 32 + sizeofcmds
    return [signatures]


def test_the_launcher_slices_are_joined_without_signatures() -> None:
    launcher = (MAC / "launcher").read_bytes()
    assert 1 in _signature_commands(launcher)
    slices = []
    count = int.from_bytes(launcher[4:8], "big")
    for index in range(count):
        _cpu, _sub, offset, size, _align = join_launcher.struct.unpack_from(">IIIII", launcher, 8 + index * 20)
        slices.append(launcher[offset:offset + size])
    assert _signature_commands(join_launcher.strip_signature(slices[0])) == [0]
    assert _signature_commands(join_launcher.join(slices)) == [0, 0]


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


def test_a_mac_without_disk_images_is_not_a_problem_of_the_app(tmp_path: Path) -> None:
    (tmp_path / "Stitchwell.app/Contents/MacOS").mkdir(parents=True)
    (tmp_path / "Stitchwell.app/Contents/MacOS/Stitchwell").touch(0o755)
    result = run("check_on_mac.sh", """
        uname() { echo Darwin; }
        hdiutil() { echo "hdiutil: create failed" >&2; return 1; }
        main --app "$HOME/Stitchwell.app" --to "$HOME" --only stick""", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "note     Saving on a USB stick was NOT tried" in result.stdout and "PROBLEM" not in result.stdout
    # and it doesn't say that everything works
    assert "DONE: No problems were found, but not everything was tried" in result.stdout


def test_the_report_has_no_name_of_the_user(tmp_path: Path) -> None:
    text = "drwxr-xr-x@ 3 emma.s emma.s  96 /Applications/Stitchwell.app\n/Users/emma/Library (msdos, mounted by emma.s)\nemma.sew Emma-test.pes\n"
    result = run("check_on_mac.sh", f"WORK=/tmp/work HOME=/Users/emma\nid() {{ echo emma.s; }}\nprintf '%s' '{text}' | anonymous", tmp_path)
    assert result.stdout == ("drwxr-xr-x@ 3 (user) (user)  96 /Applications/Stitchwell.app\n~/Library (msdos, mounted by (user))\n"
                             "emma.sew Emma-test.pes\n")


def test_a_question_which_nobody_answers_does_not_stop_the_check(tmp_path: Path) -> None:
    (tmp_path / "Desktop").mkdir()
    # Like macOS while it asks about the Desktop: whoever opens this file waits
    os.mkfifo(tmp_path / "Desktop/stitchwell-report.txt")
    result = run("check_on_mac.sh", 'QUESTION_SECONDS=1\nchoose_folder ""', tmp_path)
    assert result.stdout == str(tmp_path)


def test_the_questions_of_macos_are_explained_before_they_come(tmp_path: Path) -> None:
    result = run("check_on_mac.sh", """
        uname() { echo Darwin; }
        find_app() { :; }
        find_checks() { :; }
        choose_folder() { echo "the question about the Desktop" >&2; echo "$HOME"; }
        exec 2>&1
        TERM_PROGRAM=Apple_Terminal main --only mac""", tmp_path)
    introduction, rest = result.stdout.split("the question about the Desktop")
    for question in ("“Terminal” would like to access files in your Desktop folder.\n      Click Allow.",
                     "“Terminal” would like to access files on a removable volume.\n      Click Allow.",
                     "“Terminal” would like to record this computer’s screen and audio.\n      Click Deny."):
        assert question in introduction
    last = rest[rest.rindex("DONE"):].splitlines()
    assert last[0].startswith("DONE: ") and "roblems were found" in last[0]
    assert last[1].startswith("What to do next: send this report")
    assert last[2].strip() == str(tmp_path / "stitchwell-report.txt")


@pytest.mark.parametrize("hidden, kind", [("the screen is locked", "note"), ("", "PROBLEM")])
def test_a_locked_screen_is_not_a_problem_of_the_app(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                                     hidden: str, kind: str) -> None:
    monkeypatch.setattr(check_on_mac, "why_nothing_is_visible", lambda: hidden)
    checked = check_on_mac.CheckedApp.__new__(check_on_mac.CheckedApp)
    checked._seen(False, "0 frames per second")
    checked._seen(True, "60 frames per second")
    first, second = capsys.readouterr().out.splitlines()
    assert first.split()[:2] == ["RESULT", kind] and hidden in first
    assert second.split()[:2] == ["RESULT", "ok"]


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
