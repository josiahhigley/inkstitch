#!/bin/bash
# Installs Stitchwell on a Mac, or updates it.  Paste this line into Terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/josiahhigley/inkstitch/main/stitchwell/mac/install.sh | bash
#
# If Terminal says "Possible malware, Paste blocked": this is what macOS 26.4 and newer say to everybody who pastes a line and rarely
# uses Terminal.  Click Paste Anyway.
#
# It needs no password, no Homebrew, no Xcode and no git, and changes nothing but these places:
#   /Applications/Stitchwell.app          (or ~/Applications, if you may not write there)
#   ~/Library/Caches/Stitchwell-install   downloads, kept so that an update only loads what is new
#   ~/Library/Logs/Stitchwell             install.log
# The old version stays until the new one has passed its self-test.  Projects are never touched.  If the newest version is already
# there, nothing is downloaded and the app is only started again.
#
# The last lines say whether it worked and what to do next.  The exit code is 0 if it did, 3 if the app was installed but its window
# does not open, and something else if nothing was installed.
#
# To remove the app:  ... | bash -s -- --uninstall
#
# Files which are loaded with curl don't get the mark that makes macOS ask whether they are safe, so the app opens
# without a detour through System Settings although it isn't registered with Apple.
#
# For macOS: bash 3.2, BSD tools.  Nothing in here may read from standard input, that is this script.
set -euo pipefail
PATH="$PATH:/usr/bin:/bin:/usr/sbin:/sbin"

REPOSITORY="josiahhigley/inkstitch"
# The first one with this app is used.  After everything has been merged that is main, so both lines keep working.
BRANCHES="main claude/level-up"
# The submodule "fonts", which GitHub leaves out of its archives
FONTS_COMMIT="084eac038bf1af5a3a8b881a6cf0cc3340cf6e9b"
FONTS_URL="https://codeload.github.com/inkstitch/embroidery-fonts/tar.gz/$FONTS_COMMIT"
BUNDLE_ID="io.github.josiahhigley.stitchwell"
MINIMUM_MACOS=14
# The first time macOS checks every library
SELF_TEST_SECONDS=900
START_SECONDS=90
# Needed while installing: downloads, the unpacked parts, the new and the old version
SPACE_MB=1500

WORK="$HOME/Library/Caches/Stitchwell-install"
LOG_FOLDER="$HOME/Library/Logs/Stitchwell"
LOG="$LOG_FOLDER/install.log"
PROJECTS="$HOME/Library/Application Support/Stitchwell"
# A new version which could not be installed, for check_on_mac.sh
FAILED="$WORK/failed.app"
# How macOS has to start the app from here, see check_mac
native=

usage() {
    cat <<'TEXT'
bash install.sh [options]
  --uninstall      remove the app and its downloads, keep the projects
  --branch NAME    install this branch of the repository
  --source FOLDER  install from this copy of the repository
  --to FOLDER      put Stitchwell.app there, not into Applications
  --no-open        don't start the app at the end
  --again          install it although the newest version is already there
TEXT
}

# ---- messages ----

say() {
    printf '\n%s\n' "$*"
    log "$*"
}

note() {
    printf '   %s\n' "$*"
    log "$*"
}

log() {
    # A full disk must not stop the script here, where nobody would know why
    [ ! -d "$LOG_FOLDER" ] || { printf '%s  %s\n' "$(date '+%H:%M:%S')" "$*" >>"$LOG"; } 2>/dev/null || true
}

# In a terminal always the same line, otherwise a new line every ten seconds, so that everybody sees that it goes on
progress() {
    if [ -t 1 ]; then
        printf '\r   %s ' "$2"
    elif [ $(($1 % 10)) -eq 0 ]; then
        printf '   %s\n' "$2"
    fi
}

seconds_until_now() {
    printf '%s s' "$1"
}

# follow <seconds it may take> <function which tells how far it is>: waits for the process $job.  Fails if it takes longer
follow() {
    local seconds=0
    while kill -0 "$job" 2>/dev/null; do
        seconds=$((seconds + 1))
        [ "$seconds" -le "$1" ] || return 1
        progress "$seconds" "$("$2" "$seconds")"
        sleep 1
    done
    [ ! -t 1 ] || printf '\r%50s\r' ""
}

# Run something whose output is only for the log
quietly() {
    log "\$ $*"
    "$@" >>"$LOG" 2>&1
}

die() {
    problem="$*"
    printf '\n\nSorry, that did not work: %s\n' "$problem" >&2
    log "FAILED: $problem"
    exit 1
}

stop_job() {
    [ -n "${job:-}" ] || return 0
    # What it has started first, for example curl, which doesn't notice Ctrl+C
    pkill -P "$job" 2>/dev/null || true
    kill "$job" 2>/dev/null || true
    job=
}

finish() {
    local status=$?
    trap - EXIT ERR
    stop_job
    # Then this is the reason for everything else, and the log may not have it.  Afterwards there is room again
    if [ "$status" -ne 0 ] && [ "$(free_megabytes)" -lt 10 ] 2>/dev/null; then
        problem="The disk of this Mac is full. Please empty the Trash or delete something big."
    fi
    if [ "${locked:-}" = yes ]; then
        if [ "$status" -ne 0 ] && [ -f "$WORK/new/Stitchwell.app/Contents/Resources/check/check_on_mac.sh" ]; then
            mv "$WORK/new/Stitchwell.app" "$FAILED" || true
        fi
        rm -rf "$WORK/new" "$WORK/lock" || true
    fi
    if [ "$status" -ne 0 ] && [ -z "${told:-}" ]; then
        if [ -n "${installed:-}" ]; then
            status=3
            printf '\nINSTALLED: %s\nIt was stopped before the window was open.\nWhat to do next: open Stitchwell there.\n\n' "$installed" >&2
        else
            explain_failure "$status" >&2
        fi
    fi
    exit "$status"
}

# What has happened and what to do next.  These are the last lines, because that is where people look.
explain_failure() {
    local reason="${problem:-}" advice="solve what it says, then paste the same line again. It continues where it stopped."
    if [ "$1" -eq 130 ] || [ "$1" -eq 143 ]; then
        reason="It was stopped."
        advice="paste the same line again, it continues where it stopped."
    else
        printf '\nThe last lines of %s:\n' "$LOG"
        [ ! -f "$LOG" ] || tail -n 12 "$LOG" 2>/dev/null | LC_ALL=C cut -b 1-300 | sed 's/^/   /' || true
        # die() may have been called in another process
        [ -n "$reason" ] || [ ! -f "$LOG" ] || reason="$(sed -n 's/^[0-9:]*  FAILED: //p' "$LOG" 2>/dev/null | tail -n 1 || true)"
    fi
    printf '\nNOT INSTALLED: %s\n' "${reason:-Something unexpected went wrong, see above.}"
    [ -n "${changed:-}" ] || printf 'Nothing on this Mac was changed. If Stitchwell was there before, it still is.\n'
    printf 'What to do next: %s\n' "$advice"
    if [ -d "$FAILED" ]; then
        printf 'If it says the same again, this line finds out more:\n   bash "%s"\n\n' "$FAILED/Contents/Resources/check/check_on_mac.sh"
    else
        printf 'If it says the same again, send this file to the person who helps you:\n   %s\n\n' "$LOG"
    fi
}

# ---- downloads ----

# shasum is a Perl script, and Apple wants to leave out Perl some day
sha256() {
    { shasum -a 256 "$1" 2>/dev/null || openssl dgst -sha256 -r "$1" 2>/dev/null; } | cut -d' ' -f1
}

curl_problem() {
    case "$1" in
        5 | 6 | 7) echo "This Mac can't reach $2. Please check the internet connection." ;;
        18 | 28 | 52 | 55 | 56 | 92) echo "The connection to $2 broke off." ;;
        22) echo "$2 did not have a file which is needed, or it is overloaded." ;;
        23) echo "There is no space left to save the downloads." ;;
        35 | 51 | 53 | 54 | 58 | 59 | 60 | 77) echo "There is no secure connection to $2. A company network, a virus scanner or a wrong date on this Mac can be the reason." ;;
        *) echo "The download from $2 failed (curl $1)." ;;
    esac
}

host_of() {
    echo "$1" | cut -d/ -f3
}

# fetch <address> <file> [more options for curl]
fetch() {
    local url="$1" file="$2" status=0
    shift 2
    mkdir -p "$(dirname "$file")"
    log "GET $url"
    curl --fail --location --silent --show-error --connect-timeout 20 --speed-limit 1000 --speed-time 60 \
        --retry 4 --retry-delay 2 --retry-connrefused "$@" --output "$file.part" "$url" </dev/null 2>>"$LOG" || status=$?
    [ "$status" -eq 0 ] || return "$status"
    mv "$file.part" "$file"
}

# fetch_checked <address> <file> <SHA-256>: continues a download which broke off
fetch_checked() {
    local url="$1" file="$2" expected="$3" attempt status=0
    if [ -f "$file" ]; then
        [ "$(sha256 "$file")" != "$expected" ] || return 0
        rm -f "$file"
    fi
    for attempt in 1 2 3; do
        status=0
        fetch "$url" "$file" --continue-at - || status=$?
        if [ "$status" -eq 0 ]; then
            [ "$(sha256 "$file")" != "$expected" ] || return 0
            log "Wrong checksum: $file"
            rm -f "$file"
            status=99
        elif [ "$status" -eq 23 ]; then
            break
        elif [ "$status" -ne 18 ] && [ "$status" -ne 28 ] && [ "$status" -ne 56 ] && [ "$status" -ne 92 ]; then
            # what was there can't be continued
            rm -f "$file.part"
        fi
        [ "$attempt" -eq 3 ] || sleep 2
    done
    [ "$status" -ne 99 ] || die "A file arrived damaged: $(basename "$file")"
    die "$(curl_problem "$status" "$(host_of "$url")")"
}

fetch_archive() {
    local status=0
    # GitHub makes these archives when they are asked for, so there is no size and nothing to continue
    fetch "$1" "$2" || status=$?
    [ "$status" -eq 0 ] || die "$(curl_problem "$status" "$(host_of "$1")")"
    gzip -t "$2" 2>>"$LOG" || { rm -f "$2"; die "A file arrived damaged: $(basename "$2")"; }
}

fetch_parts() {
    local expected url _size
    while read -r expected _size url; do
        [ "${expected:0:1}" = "#" ] || fetch_checked "$url" "$WORK/downloads/$(basename "$url")" "$expected"
    done <"$1"
    [ -f "$2" ] || fetch_archive "$FONTS_URL" "$2"
}

megabytes_in() {
    # du complains when a file gets its final name at that moment
    { du -sk "$1" 2>/dev/null || true; } | awk '{size = $1} END {print int(size / 1000)}'
}

# Everything which isn't needed any more, so the downloads don't grow with every update
remove_old_parts() {
    local file name
    for file in "$WORK/downloads"/*; do
        name="$(basename "$file")"
        name="${name%.part}"
        grep -qF "/$name" "$1" || [ "$name" = "$2" ] || rm -rf "$file"
    done
}

download_parts() {
    local list="$1" fonts="$2" total
    mkdir -p "$WORK/downloads"
    remove_old_parts "$list" "$(basename "$fonts")"
    # 68 MB for the fonts
    total="$(awk '!/^#/ {sum += $2} END {print int(sum / 1000000) + 68}' "$list")"
    loaded() {
        local size
        size="$(megabytes_in "$WORK/downloads")"
        [ "$size" -le "$total" ] || size="$total"
        printf '%s of about %s MB' "$size" "$total"
    }
    note "$(loaded) are already here."
    fetch_parts "$list" "$fonts" &
    job=$!
    follow 86400 loaded || die "The downloads take too long."
    # It has told what was wrong
    wait "$job" || { job=; exit 1; }
    job=
    note "All parts are here."
}

find_branch() {
    local branch
    for branch in $BRANCHES; do
        if curl -fsSL --connect-timeout 20 --retry 3 -o /dev/null \
            "https://raw.githubusercontent.com/$REPOSITORY/$branch/stitchwell/mac/Info.plist" </dev/null 2>>"$LOG"; then
            echo "$branch"
            return
        fi
    done
}

# The newest commit of a branch, or nothing.  GitHub tells it to every git, and this needs none
newest_commit() {
    fetch "https://github.com/$REPOSITORY/info/refs?service=git-upload-pack" "$WORK/new/branches" || return 0
    LC_ALL=C tr -d '\000' <"$WORK/new/branches" | LC_ALL=C sed -n "s,^....\([0-9a-f]\{40\}\) refs/heads/$1\$,\1,p"
}

# ---- the Mac ----

# Nothing if df says something else than usual.  The number before the percentage, because names of disks can have spaces
free_megabytes() {
    { df -Pk "$WORK" 2>/dev/null || true; } | awk 'NR == 2 {for (i = 2; i <= NF; i++) if ($i ~ /^[0-9]+%$/) {print int($(i - 1) / 1000); exit}}'
}

check_mac() {
    [ "$(uname -s)" = Darwin ] || die "Stitchwell is an app for the Mac."
    local version
    version="$(sw_vers -productVersion)"
    log "macOS $version, $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true), $(uname -m), bash $BASH_VERSION"
    if [ "${version%%.*}" -lt "$MINIMUM_MACOS" ]; then
        die "This Mac has macOS $version, but Stitchwell needs macOS $MINIMUM_MACOS (Sonoma) or newer. Look for an update in System Settings > General > Software Update."
    fi
    # A Terminal which runs in Rosetta says x86_64 on Macs with Apple silicon, too
    if [ "$(uname -m)" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
        architecture=arm64
    else
        architecture=x86_64
    fi
    # Such a Terminal would also start the half of our launcher which is for Intel processors
    [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" != 1 ] || native="arch -arm64"
    [ "$(id -u)" -ne 0 ] || die "Please run this without sudo, as the person who will use the app."

    local free
    free="$(free_megabytes)"
    log "${free:-Nobody knows how many} MB free"
    [ "${free:-$SPACE_MB}" -ge "$SPACE_MB" ] || die "There are only $free MB free on this Mac, and $SPACE_MB MB are needed for a moment. Please empty the Trash or delete something big, then run this again."
}

is_stitchwell() {
    grep -qF "$BUNDLE_ID" "$1/Contents/Info.plist" 2>/dev/null
}

# info_value <app> <key>
info_value() {
    sed -n "/<key>$2<\/key>/{n;s/.*<string>\(.*\)<\/string>.*/\1/p;}" "$1/Contents/Info.plist" 2>/dev/null || true
}

# is_up_to_date <app> <commit>: it is this version, for the processor of this Mac, and nothing in it is damaged
is_up_to_date() {
    [ -n "$2" ] && is_stitchwell "$1" || return 1
    [ "$(info_value "$1" StitchwellCommit) $(info_value "$1" StitchwellProcessor)" = "$2 $architecture" ] || return 1
    quietly codesign --verify --deep --strict "$1" || { note "It is already here, but damaged."; return 1; }
}

choose_folder() {
    local folder
    for folder in /Applications "$HOME/Applications"; do
        if is_stitchwell "$folder/Stitchwell.app" && [ -w "$folder" ]; then
            echo "$folder"
            return
        fi
    done
    if [ -w /Applications ]; then
        echo /Applications
    else
        mkdir -p "$HOME/Applications"
        echo "$HOME/Applications"
    fi
}

quit_app() {
    local tries=0
    # Only the name of the program: the whole command line could also belong to a shell which starts Stitchwell
    pgrep -U "$(id -u)" -x Stitchwell >/dev/null 2>&1 || return 0
    note "Closing Stitchwell. It saves the last change before."
    pkill -TERM -U "$(id -u)" -x Stitchwell || true
    while pgrep -U "$(id -u)" -x Stitchwell >/dev/null 2>&1; do
        tries=$((tries + 1))
        [ "$tries" -lt 20 ] || pkill -KILL -U "$(id -u)" -x Stitchwell || true
        [ "$tries" -lt 25 ] || die "Stitchwell is still open. Please quit it (Cmd+Q), then run this again."
        sleep 0.5
    done
}

sign() {
    # Some programs which run a terminal put the mark on every file that is written in it
    quietly xattr -cr "$1" || true
    # The launcher is one file for arm64 and Intel.  The arm64 half is signed by the linker, the Intel half is not.
    # macOS 27 refuses to sign that mixed program: "main executable failed strict validation".
    quietly codesign --remove-signature "$1/Contents/MacOS/Stitchwell" || true
    # No certificate, only the seal which macOS wants to see.  The requirement lets macOS recognize the next version as the
    # same app, so it doesn't ask again for the folders and USB sticks.
    quietly codesign --force --sign - --identifier "$BUNDLE_ID" --requirements "=designated => identifier \"$BUNDLE_ID\"" "$1" ||
        quietly codesign --force --sign - "$1" || die "macOS could not sign the app."
    # The files which codesign has written
    quietly xattr -cr "$1" || true
    quietly codesign --verify --deep --strict --verbose=2 "$1" || die "The signature of the app is not valid."
}

self_test() {
    local status=0
    log "Self-test"
    # shellcheck disable=SC2086
    STITCHWELL_QUIET=1 $native "$1/Contents/MacOS/Stitchwell" --self-test >>"$LOG" 2>&1 </dev/null &
    job=$!
    if ! follow "$SELF_TEST_SECONDS" seconds_until_now; then
        describe_hang "$job"
        kill -KILL "$job" 2>/dev/null || true
        # Without this bash tells her about it in its own words
        wait "$job" 2>/dev/null || true
        die "The new version does not react."
    fi
    wait "$job" 2>/dev/null || status=$?
    job=
    log "The self-test ended with $status"
    if [ "$status" -gt 128 ]; then
        log_crash
        die "The new version crashed (signal $((status - 128)))."
    fi
    [ "$status" -eq 0 ] || die "The new version did not pass its self-test."
    # Did the test change anything inside the app?  macOS would refuse to open it the next time.
    quietly codesign --verify --deep --strict "$1" || die "The app changed itself during the self-test."
    note "$(grep -c '^ok  ' "$LOG" || true) tests passed."
}

# macOS needs a moment to write down why a program has crashed
log_crash() {
    local report
    sleep 5
    report="$(find "$HOME/Library/Logs/DiagnosticReports" -name 'Stitchwell*' -mmin -5 2>/dev/null | tail -n 1 || true)"
    [ -n "$report" ] || { log "macOS has no crash report"; return 0; }
    log "$report"
    grep -E '"(exception|termination|asi|osVersion|symbol)"' "$report" | head -n 40 | cut -c 1-400 >>"$LOG" || true
}

# What a Stitchwell does which doesn't go on.  First macOS looks at it from the outside, then every thread of Python tells where it is.
describe_hang() {
    local sampler tries=0
    log "Process $1 hangs"
    sample "$1" 2 -file "$WORK/new/sample.txt" >/dev/null 2>&1 </dev/null &
    sampler=$!
    while [ "$tries" -lt 20 ] && kill -0 "$sampler" 2>/dev/null; do
        tries=$((tries + 1))
        sleep 1
    done
    kill -KILL "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    head -n 120 "$WORK/new/sample.txt" 2>/dev/null | LC_ALL=C cut -b 1-200 >>"$LOG" || true
    kill -USR2 "$1" 2>/dev/null || true
    sleep 1
}

times_logged() {
    { grep "$1" "$LOG_FOLDER/stitchwell.log" 2>/dev/null || true; } | wc -l
}

# Starts the app and waits until its page is there.  Fails if it isn't
start_app() {
    local ready failed pid seconds=0
    ready="$(times_logged "Ready after")"
    failed="$(times_logged "The app can't start")"
    note "Opening it. The first time macOS looks at every part of it, which can take a minute."
    if ! open "$1" 2>&1 | tee -a "$LOG"; then
        note "macOS did not open it. Is somebody logged in on the screen of this Mac?"
        return 1
    fi
    while [ "$(times_logged "Ready after")" = "$ready" ]; do
        seconds=$((seconds + 1))
        # The app itself gives up after 45 seconds
        if [ "$seconds" -gt "$START_SECONDS" ] || [ "$(times_logged "The app can't start")" != "$failed" ]; then
            if [ "$seconds" -gt "$START_SECONDS" ]; then
                for pid in $(pgrep -U "$(id -u)" -x Stitchwell || true); do describe_hang "$pid"; done
            fi
            printf '\nThe last lines of its log:\n'
            tail -n 40 "$LOG_FOLDER/stitchwell.log" 2>/dev/null | LC_ALL=C cut -b 1-300 | tee -a "$LOG" | tail -n 12 | sed 's/^/   /' || true
            tail -n 80 "$LOG_FOLDER/output.log" >>"$LOG" 2>/dev/null || true
            return 1
        fi
        progress "$seconds" "$(seconds_until_now "$seconds")"
        sleep 1
    done
    [ ! -t 1 ] || printf '\r%50s\r' ""
    log "The window was ready after about $seconds seconds"
}

# The last lines of an installation which worked
conclude() {
    local app="$1" words="$2" check="$1/Contents/Resources/check/check_on_mac.sh"
    installed="$app"
    if [ -n "$3" ] && ! start_app "$app"; then
        told=yes
        printf '\nINSTALLED, BUT ITS WINDOW DOES NOT OPEN: %s\n' "$app"
        printf 'What to do next: this line finds out why, and writes a report for the person who helps you.\n   bash "%s"\n\n' "$check"
        exit 3
    fi
    [ -z "$3" ] || words="$words Its window is open."
    say "DONE: $words"
    printf 'What to do next: use it. If something does not work, this line looks at everything and writes a report:\n   bash "%s"\n\n' "$check"
}

stop_on_signals() {
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
}

put_in_place() {
    # Not in $WORK/new, so that finish() never deletes the only app which works
    local new="$1" target="$2" old="$WORK/old.app"
    # Ctrl+C or closing the window must not stop it when there is no app or only a half one
    trap '' INT TERM HUP
    if [ -e "$target" ]; then
        is_stitchwell "$target" || die "There is another program with the name $target."
        rm -rf "$old"
        mv "$target" "$old" 2>>"$LOG" || die "macOS did not allow this terminal to replace the old version. Allow it in System Settings > Privacy & Security > App Management. Or drag Stitchwell from the Applications folder to the Trash (your projects are kept), then run this again."
    fi
    if ! mv "$new" "$target" 2>>"$LOG"; then
        rm -rf "$target" 2>>"$LOG" || true
        if [ -e "$old" ] && { [ -e "$target" ] || ! mv "$old" "$target" 2>>"$LOG"; }; then
            changed=yes
            die "The app could not be copied to $(dirname "$target"). The old version is here now: $old"
        fi
        die "The app could not be copied to $(dirname "$target")."
    fi
    changed=yes
    # The new one is there, so the next installation can try this again
    rm -rf "$old" 2>>"$LOG" || true
    stop_on_signals
    local register=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
    [ ! -x "$register" ] || quietly "$register" -f "$target" || true
}

uninstall() {
    local folder found=
    quit_app
    for folder in "${1:-/Applications}" "$HOME/Applications"; do
        if is_stitchwell "$folder/Stitchwell.app"; then
            rm -rf "$folder/Stitchwell.app" || die "Please drag Stitchwell from $folder to the Trash."
            found=yes
        fi
    done
    rm -rf "$WORK"
    if [ -n "$found" ]; then say "Stitchwell has been removed."; else say "Stitchwell is not installed."; fi
    [ ! -d "$PROJECTS" ] || note "The projects are still here: $PROJECTS"
}

start_time() {
    LC_ALL=C ps -o lstart= -p "$1" 2>/dev/null || true
}

# When a Mac was switched off during an installation, the number in the lock can belong to any other program
is_installing() {
    [ -s "$WORK/lock/started" ] && [ "$(start_time "$(cat "$WORK/lock/pid")")" = "$(cat "$WORK/lock/started")" ]
}

main() {
    local branch="" source="" folder="" open_app=yes action=install again="" commit=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --uninstall) action=uninstall ;;
            --no-open) open_app= ;;
            --again) again=yes ;;
            --branch | --source | --to)
                [ $# -gt 1 ] || { usage; exit 2; }
                case "$1" in
                    --branch) branch="$2" ;;
                    --source) source="$(cd "$2" && pwd)" ;;
                    --to) mkdir -p "$2" && folder="$(cd "$2" && pwd)" ;;
                esac
                shift
                ;;
            *) usage; exit 2 ;;
        esac
        shift
    done

    trap finish EXIT
    mkdir -p "$WORK" "$LOG_FOLDER" || die "Your home folder can't be written. Is the disk of this Mac full?"
    if ! mkdir "$WORK/lock" 2>/dev/null && is_installing; then
        told=yes
        printf '\nNOT INSTALLED: Stitchwell is already being installed in another window.\n' >&2
        printf 'What to do next: look there and wait for its last lines.\n\n' >&2
        exit 1
    fi
    locked=yes
    stop_on_signals
    { echo $$ >"$WORK/lock/pid" && start_time $$ >"$WORK/lock/started"; } || die "Nothing can be written. Is the disk of this Mac full?"
    [ ! -f "$LOG" ] || mv "$LOG" "$LOG_FOLDER/install.previous.log"
    printf 'Stitchwell, %s\n' "$(date)" >"$LOG"
    # For what nobody has thought of
    set -E
    trap 'log "Line $LINENO, $BASH_COMMAND: $?"' ERR
    # A Mac which falls asleep would not go on
    ! command -v caffeinate >/dev/null || caffeinate -i -w $$ >/dev/null 2>&1 </dev/null &

    if [ "$action" = uninstall ]; then
        uninstall "$folder"
        return
    fi

    printf '\nStitchwell for the Mac\n'
    rm -rf "$WORK/new" "$FAILED"
    check_mac
    [ -n "$folder" ] || folder="$(choose_folder)"

    local archive=""
    mkdir -p "$WORK/new"
    if [ -z "$source" ]; then
        say "1 of 5  Looking for the newest version"
        [ -n "$branch" ] || branch="$(find_branch)"
        [ -n "$branch" ] || die "This Mac can't reach GitHub. Please check the internet connection."
        commit="$(newest_commit "$branch")"
        note "Branch $branch, version ${commit:0:12}"
        if [ -z "$again" ] && is_up_to_date "$folder/Stitchwell.app" "$commit"; then
            [ -z "$open_app" ] || quit_app
            conclude "$folder/Stitchwell.app" "The newest version is already in $folder, so nothing was downloaded or changed." "$open_app"
            return
        fi
        archive="$WORK/new/source.tar.gz"
        fetch_archive "https://codeload.github.com/$REPOSITORY/tar.gz/${commit:-refs/heads/$branch}" "$archive"
        source="$WORK/new/source"
        mkdir "$source"
        tar -xzf "$archive" -C "$source" --strip-components 1 2>>"$LOG" || die "The source could not be unpacked."
    else
        say "1 of 5  Using $source"
    fi
    local mac="$source/stitchwell/mac" list="$source/stitchwell/mac/downloads-$architecture.txt"
    [ -f "$list" ] || die "This version of Stitchwell does not know this Mac ($architecture)."

    say "2 of 5  Downloading. The first time this can take a few minutes."
    local fonts="$WORK/downloads/fonts-$FONTS_COMMIT.tar.gz"
    download_parts "$list" "$fonts"

    say "3 of 5  Putting the app together. This takes about a minute."
    local python="$WORK/new/python/bin/python3.12" app="$WORK/new/Stitchwell.app"
    tar -xzf "$WORK/downloads/$(awk '!/^#/ {print $3; exit}' "$list" | sed 's,.*/,,')" -C "$WORK/new" 2>>"$LOG" || die "Python could not be unpacked."
    quietly xattr -cr "$WORK/new/python" || true
    # STITCHWELL_TEST_PYTHON: for tests on other systems, where the Python for the Mac can't run
    quietly "${STITCHWELL_TEST_PYTHON:-$python}" -I "$mac/assemble.py" --app "$app" --source "$source" ${archive:+--source-archive "$archive"} \
        --python "$WORK/new/python" --list "$list" --downloads "$WORK/downloads" --fonts "$fonts" &
    job=$!
    follow 1800 seconds_until_now || die "Putting the app together takes too long."
    wait "$job" || die "The app could not be put together."
    job=
    sign "$app"

    say "4 of 5  Testing it: a picture and a name become a file for the machine. The first time this can take some minutes."
    if [ -z "${STITCHWELL_TEST_PYTHON:-}" ]; then self_test "$app"; else note "Not possible on this system."; fi

    say "5 of 5  Installing"
    quit_app
    put_in_place "$app" "$folder/Stitchwell.app"
    note "To keep it in the Dock: right-click its icon there, then Options > Keep in Dock."
    conclude "$folder/Stitchwell.app" "$(cat "$folder/Stitchwell.app/Contents/Resources/app/VERSION") is in $folder." "$open_app"
}

# At the very end, so that nothing runs if only half of this file arrived
main "$@"
