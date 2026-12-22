#!/bin/bash
# Tries Stitchwell on this Mac after the installation and writes one report for the people who make it.  Paste into Terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/josiahhigley/inkstitch/main/stitchwell/mac/check_on_mac.sh | bash
#
# or, without the internet:
#
#   bash /Applications/Stitchwell.app/Contents/Resources/check/check_on_mac.sh
#
# The results are on the Desktop: stitchwell-report.txt, short enough for a chat, and pictures with names like
# stitchwell-window.jpg.  It takes two to five minutes, needs no password and works in its own temporary folder.
# Projects and settings are neither read nor changed.  A disk image is used in place of a USB stick.
#
# For macOS: bash 3.2, BSD tools.  Nothing in here may read from standard input, that is this script.  Never use git, python3,
# lipo or otool: on Macs without Xcode they are only a question whether it should be installed.
#
# There is no "set -e", because what fails is a result here.
set -uo pipefail
PATH="$PATH:/usr/bin:/bin:/usr/sbin:/sbin"

REPOSITORY="josiahhigley/inkstitch"
BRANCHES="main claude/level-up"
BUNDLE_ID="io.github.josiahhigley.stitchwell"
MINIMUM_MACOS=14
# Of the report.  Each part has its own limit.
MAX_BYTES=58000
STICK="STITCHTEST"

usage() {
    cat <<'TEXT'
bash check_on_mac.sh [options]
  --app PATH      check this Stitchwell.app
  --to FOLDER     put the results there, not on the Desktop
  --only PART     only this part: mac, app, test, stick, photo, window, finder or logs
TEXT
}

# ---- helpers ----

# ok, note or PROBLEM, and one sentence.  These lines are repeated at the top of the report.
result() {
    printf 'RESULT %-8s %s\n' "$1" "$2"
}

show() {
    printf '\n$ %s\n' "$*"
    "$@" 2>&1
}

value() {
    "$@" 2>/dev/null || printf '?'
}

# Leave out the middle of what is too long
shorten() {
    local size
    size="$(wc -c <"$1" | tr -d ' ')"
    if [ "$size" -le "$2" ]; then
        cat "$1"
    else
        head -c $(($2 / 2)) "$1"
        printf '\n[... %s bytes are left out ...]\n' $((size - $2))
        tail -c $(($2 / 2)) "$1"
    fi
}

for_sed() {
    printf '%s' "$1" | sed 's/[][\\.*^$|]/\\&/g'
}

# Without the name of the user and without endless lines
anonymous() {
    LC_ALL=C sed -e "s|$(for_sed "$WORK")|(temporary folder)|g" -e "s|$(for_sed "$HOME")|~|g" | LC_ALL=C cut -b 1-600
}

stop_job() {
    [ -n "${job:-}" ] || return 0
    # It has its own group, so everything it has started is stopped, too
    kill -TERM -- "-$job" 2>/dev/null || true
    sleep 1
    kill -KILL -- "-$job" 2>/dev/null || true
    job=
}

# limited <seconds> <file for the output> <function>
limited() {
    local limit="$1" output="$2" end=$((SECONDS + $1)) status=0
    set -m
    "$3" >"$output" 2>&1 </dev/null &
    job=$!
    set +m
    while kill -0 "$job" 2>/dev/null; do
        if [ "$SECONDS" -ge "$end" ]; then
            stop_job
            printf '\n' >>"$output"
            result PROBLEM "This took more than $limit seconds and was stopped: $3" >>"$output"
            return 1
        fi
        sleep 0.5
    done
    wait "$job" 2>/dev/null || status=$?
    job=
    return "$status"
}

# part <name> <seconds> <bytes> <title> <function>
part() {
    [ -z "$only" ] || [ "$only" = "$1" ] || return 0
    local started=$SECONDS output="$WORK/$1.txt" mark="ok"
    printf '   %-44s' "$4"
    limited "$2" "$output" "$5"
    ! grep -q '^RESULT PROBLEM' "$output" || mark="has problems"
    printf '%s (%s s)\n' "$mark" "$((SECONDS - started))"
    {
        printf '\n\n======== %s (%s s) ========\n' "$4" "$((SECONDS - started))"
        shorten "$output" "$3"
    } >>"$WORK/details.txt"
    grep '^RESULT' "$output" >>"$WORK/results.txt" || true
}

finish() {
    trap - EXIT
    stop_job
    [ -z "${SECOND_APP:-}" ] || [ ! -f "$SECOND_APP" ] || kill -KILL "$(cat "$SECOND_APP")" 2>/dev/null
    local path
    path="$(cat "$WORK/mounted" 2>/dev/null)"
    [ -z "$path" ] || [ ! -d "$path" ] || hdiutil detach "$path" -force >/dev/null 2>&1
    # Somebody has stopped it
    [ -s "$target/stitchwell-report.txt" ] || write_report
    rm -rf "$WORK"
}

die() {
    printf '\nSorry, that did not work: %s\n\n' "$*" >&2
    exit 1
}

# ---- before ----

find_app() {
    local folder
    for folder in /Applications "$HOME/Applications"; do
        if [ -d "$folder/Stitchwell.app" ]; then
            printf '%s' "$folder/Stitchwell.app"
            return
        fi
    done
}

# check_on_mac.py: next to this file, or the newest one, or the one in the app
find_checks() {
    local folder branch url
    if [ -n "${BASH_SOURCE[0]:-}" ]; then
        folder="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        if [ -f "$folder/check_on_mac.py" ]; then
            printf '%s' "$folder/check_on_mac.py"
            return
        fi
    fi
    for branch in $BRANCHES; do
        url="https://raw.githubusercontent.com/$REPOSITORY/$branch/stitchwell/mac/check_on_mac.py"
        if curl -fsSL --connect-timeout 10 --max-time 30 -o "$WORK/check_on_mac.py" "$url" </dev/null 2>/dev/null; then
            printf '%s' "$WORK/check_on_mac.py"
            return
        fi
    done
    printf '%s' "$APP/Contents/Resources/check/check_on_mac.py"
}

# Asks now for the permission to write on the Desktop, not after some minutes
choose_folder() {
    local folder
    for folder in "$1" "$HOME/Desktop" "$HOME"; do
        if [ -n "$folder" ] && { : >"$folder/stitchwell-report.txt"; } 2>/dev/null; then
            printf '%s' "$folder"
            return
        fi
    done
}

# Run a part of check_on_mac.py with the Python inside the app, in the process of the app
in_app() {
    STITCHWELL_HOME="$WORK/home" STITCHWELL_QUIET=1 "$PROGRAM" \
        -c 'import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name="__main__")' "$CHECKS" "$@" </dev/null
}

# ---- the parts ----

check_mac() {
    local version chip memory session
    version="$(value sw_vers -productVersion)"
    chip="$(value sysctl -n machdep.cpu.brand_string)"
    memory="$(value sysctl -n hw.memsize | awk '{printf "%d", $1 / 1073741824}')"
    result "$([ "${version%%.*}" -ge "$MINIMUM_MACOS" ] 2>/dev/null && echo ok || echo PROBLEM)" "macOS $version, $chip, $memory GB memory"
    show sw_vers
    echo "model $(value sysctl -n hw.model), $(uname -m), $(value sysctl -n hw.ncpu) cores, Rosetta $(value sysctl -n sysctl.proc_translated)"
    echo "bash $BASH_VERSION in ${TERM_PROGRAM:-an unknown terminal}, language $(value defaults read -g AppleLocale)"
    echo "appearance $(defaults read -g AppleInterfaceStyle 2>/dev/null || echo Light)"
    # Somebody who has logged in on the screen, not over the network
    session="$(value launchctl managername)"
    [ "$session" = Aqua ] || result note "Nobody seems to be logged in on the screen of this Mac ($session), so windows can't open"
    show df -Ph "$HOME"
    system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset|Cores|Metal|Resolution|UI Looks'
}

check_app() {
    local version marked
    version="$(value defaults read "$APP/Contents/Info" CFBundleShortVersionString)"
    result ok "Stitchwell $version, commit $(value defaults read "$APP/Contents/Info" StitchwellCommit | cut -c 1-12), in $APP"
    ls -ld "$APP"
    echo "$(du -sk "$APP" | awk '{print int($1 / 1000)}') MB"
    cat "$APP/Contents/Resources/app/VERSION"
    file "$PROGRAM"

    if show codesign --verify --deep --strict --verbose=2 "$APP"; then
        result ok "The signature is valid"
    else
        result PROBLEM "The signature is not valid"
    fi
    show codesign --display --verbose=2 --requirements - "$APP"
    marked="$(find "$APP" -xattrname com.apple.quarantine 2>/dev/null | wc -l | tr -d ' ')"
    if [ "$marked" = 0 ]; then
        result ok "No file of the app has the quarantine mark"
    else
        result PROBLEM "$marked files have the quarantine mark, so macOS may refuse to open the app"
    fi
    show xattr -l "$APP"
    # Always "rejected", because the app isn't registered with Apple.  It only matters for files with the quarantine mark.
    show spctl --assess --type execute --verbose=2 "$APP"
    echo
    echo "All copies which macOS knows:"
    mdfind "kMDItemCFBundleIdentifier == '$BUNDLE_ID'" 2>/dev/null
}

check_self_test() {
    local started=$SECONDS
    if STITCHWELL_QUIET=1 "$PROGRAM" --self-test >"$WORK/self-test.txt" 2>&1; then
        result ok "Self-test in $((SECONDS - started)) seconds: $(awk '$1 == "ok" {printf "%s%s %s s", comma, $2, $3; comma = ", "}' "$WORK/self-test.txt")"
    else
        result PROBLEM "The self-test failed: $(tail -n 1 "$WORK/self-test.txt")"
    fi
    cat "$WORK/self-test.txt"
}

# The place of the disk image, or nothing
attach_stick() {
    local path
    hdiutil attach "$@" "$WORK/stick.dmg" >"$WORK/attached.txt" 2>&1
    path="$(grep -o '/Volumes/.*' "$WORK/attached.txt" | head -n 1)"
    printf '%s' "$path" >"$WORK/mounted"
    printf '%s' "$path"
}

make_stick() {
    local format
    # A partition like on a real stick.  The names of the format differ between versions of macOS.
    for format in "MS-DOS FAT32" "FAT32" "MS-DOS"; do
        echo "hdiutil create -fs \"$format\""
        rm -f "$WORK/stick.dmg"
        hdiutil create -size 80m -layout MBRSPUD -fs "$format" -volname "$STICK" "$WORK/stick.dmg" 2>&1 && return 0
    done
    return 1
}

check_stick() {
    local path hidden
    make_stick || { result PROBLEM "hdiutil can't make a disk image"; return; }
    path="$(attach_stick)"
    cat "$WORK/attached.txt"
    [ -n "$path" ] || { result PROBLEM "The disk image was not opened"; return; }

    show diskutil list external physical
    show diskutil list external
    printf '\n$ diskutil info -plist %s\n' "$path"
    diskutil info -plist "$path" 2>&1 | plutil -p -
    show mount | grep -F "$path"

    echo
    STITCHWELL_TEST_STICK="$path" in_app stick "$path"

    if [ -d "$path" ]; then
        result PROBLEM "The stick is still there after the app has ejected it"
        show diskutil eject "$path"
        show lsof "$path"
        [ ! -d "$path" ] || hdiutil detach "$path" -force
    else
        result ok "The stick was ejected"
    fi
    path="$(attach_stick -readonly -nobrowse)"
    [ -n "$path" ] || { result PROBLEM "The disk image was not opened a second time"; return; }
    show ls -la "$path"
    # macOS makes "._.Trashes" itself, which no machine takes for a design
    hidden="$(find "$path" -iname '._*.pes' 2>/dev/null)"
    if [ -n "$hidden" ]; then
        result PROBLEM "There is a hidden file next to the design: $hidden"
    else
        result ok "There is no hidden \"._\" file next to the design"
    fi
    if [ "$(head -c 4 "$path/Emma-test.pes" 2>/dev/null)" = "#PES" ]; then
        result ok "The PES file is on the stick"
    else
        result PROBLEM "The PES file is not on the stick"
    fi
    hdiutil detach "$path" -force
}

check_photo() {
    in_app photo "$APP/Contents/Resources/app/stitchwell/self_test.jpg" "$PICTURES"
}

check_window() {
    # If it doesn't close by itself, it is stopped after a while
    if in_app window "$PICTURES"; then result ok "The window has closed"; else result PROBLEM "The app ended with an error"; fi
}

# As if somebody opens a design with a double click: a second Stitchwell with its own folder
check_finder() {
    local home="$WORK/finder" log="$WORK/finder/logs/stitchwell.log" older pid="" tries=0
    mkdir -p "$home"
    in_app design "$WORK/Rose test.pes" || { result PROBLEM "There is no design to open"; return; }
    older=" $(pgrep -x Stitchwell | tr '\n' ' ') "
    echo "already open:$older"
    show open -n -a "$APP" --env STITCHWELL_HOME="$home" "$WORK/Rose test.pes" || { result PROBLEM "macOS did not open the app"; return; }
    while [ "$tries" -lt 80 ] && ! grep -q 'Opening' "$log" 2>/dev/null; do
        tries=$((tries + 1))
        sleep 0.5
    done
    for pid in $(pgrep -x Stitchwell); do
        case "$older" in *" $pid "*) pid="" ;; *) break ;; esac
    done
    echo "$pid" >"$SECOND_APP"
    echo "process $pid, after $((tries / 2)) seconds"
    cat "$log" 2>/dev/null
    if ! grep -q 'Opening' "$log" 2>/dev/null; then
        result PROBLEM "The app was started with a design, but did not open it"
    fi
    sleep 5
    in_app opened "$home"

    # Without the permission this is only the background, or nothing
    screencapture -x "$WORK/screen.png" 2>&1
    sips -s format jpeg -s formatOptions 70 -Z 1600 "$WORK/screen.png" --out "$PICTURES/stitchwell-screen.jpg" >/dev/null 2>&1
    if [ -s "$PICTURES/stitchwell-screen.jpg" ]; then
        result ok "stitchwell-screen.jpg shows the screen, if this terminal may record it"
    else
        result note "No picture of the screen: allow this terminal in System Settings > Privacy & Security > Screen & System Audio Recording"
    fi

    [ -n "$pid" ] || { result PROBLEM "The app is not running any more"; return; }
    kill -TERM "$pid"
    tries=0
    while [ "$tries" -lt 30 ] && kill -0 "$pid" 2>/dev/null; do
        tries=$((tries + 1))
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        result PROBLEM "The app does not quit"
        kill -KILL "$pid"
    else
        result ok "The app has quit after about $((tries / 2)) seconds"
    fi
    rm -f "$SECOND_APP"
    show tail -n 5 "$home/logs/output.log"
}

check_logs() {
    local folder="$HOME/Library/Logs/Stitchwell" crashes="$HOME/Library/Logs/DiagnosticReports" name file count
    for name in install.log stitchwell.log output.log launcher.log; do
        [ -f "$folder/$name" ] || continue
        echo
        echo "---- $name: $(wc -l <"$folder/$name" | tr -d ' ') lines, the last ones are"
        tail -n 25 "$folder/$name" | LC_ALL=C cut -b 1-300
    done
    count="$(find "$crashes" -name 'Stitchwell*' -mtime -2 2>/dev/null | wc -l | tr -d ' ')"
    if [ "$count" = 0 ]; then
        result ok "macOS has no crash reports of the last two days"
        return
    fi
    result PROBLEM "macOS has $count crash reports of the last two days"
    file="$(find "$crashes" -name 'Stitchwell*' -mtime -2 -print0 | xargs -0 ls -t | head -n 1)"
    echo
    echo "---- $(basename "$file")"
    grep -E '"(captureTime|exception|termination|asi|lastExceptionBacktrace|osVersion)"' "$file" | LC_ALL=C cut -b 1-500
    grep -E '"symbol"' "$file" | head -n 25 | LC_ALL=C cut -b 1-160
}

# ---- everything ----

write_report() {
    {
        echo "Stitchwell on this Mac, $(date '+%Y-%m-%d %H:%M'), $SECONDS seconds"
        echo
        # What needs attention comes first
        grep '^RESULT PROBLEM' "$WORK/results.txt" | cut -d ' ' -f 2-
        grep '^RESULT note' "$WORK/results.txt" | cut -d ' ' -f 2-
        grep '^RESULT ok' "$WORK/results.txt" | cut -d ' ' -f 2-
        echo
        echo "Pictures: $(cd "$PICTURES" && find . -name '*.jpg' | tr '\n' ' ')"
        grep -v '^RESULT' "$WORK/details.txt"
    } | anonymous >"$WORK/report.txt"
    shorten "$WORK/report.txt" "$MAX_BYTES" >"$target/stitchwell-report.txt"
}

main() {
    local folder="" count
    APP="" only=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --app | --to | --only)
                [ $# -gt 1 ] || { usage; exit 2; }
                case "$1" in
                    --app) APP="${2%/}" ;;
                    --to) mkdir -p "$2" && folder="$(cd "$2" && pwd)" ;;
                    --only) only="$2" ;;
                esac
                shift
                ;;
            *) usage; exit 2 ;;
        esac
        shift
    done
    [ "$(uname -s)" = Darwin ] || die "This is only for a Mac."
    [ -n "$APP" ] || APP="$(find_app)"
    PROGRAM="$APP/Contents/MacOS/Stitchwell"
    [ -x "$PROGRAM" ] || die "Stitchwell is not installed. Run install.sh first."

    WORK="$(mktemp -d "${TMPDIR:-/tmp}/stitchwell-check.XXXXXX")" || die "There is no place for temporary files."
    PICTURES="$WORK/pictures"
    SECOND_APP="$WORK/second-app"
    mkdir "$PICTURES" "$WORK/home"
    touch "$WORK/details.txt" "$WORK/results.txt"
    target="$(choose_folder "$folder")"
    [ -n "$target" ] || die "The report can't be written into the home folder."
    trap finish EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    CHECKS="$(find_checks)"

    cat <<'TEXT'

Checking Stitchwell on this Mac. This takes two to five minutes.
A window of Stitchwell opens twice and closes by itself, please don't use it.
If macOS asks whether this terminal may use the Desktop or a removable volume, click Allow.

TEXT
    part mac 30 4000 "This Mac" check_mac
    part app 60 5000 "The installed app" check_app
    part test 240 4000 "Photo, clip art, name and file (self-test)" check_self_test
    part stick 100 14000 "A disk image as a USB stick" check_stick
    part photo 60 5000 "Finding the subject of a photo" check_photo
    part window 75 6000 "The window" check_window
    part finder 75 6000 "Opening a design from the Finder" check_finder
    part logs 20 10000 "Logs and crash reports" check_logs

    rm -f "$target"/stitchwell-{window,page,screen,subject}.jpg
    cp "$PICTURES"/*.jpg "$target/" 2>/dev/null
    write_report
    count="$(grep -c '^RESULT PROBLEM' "$WORK/results.txt")"
    printf '\n'
    grep '^RESULT PROBLEM' "$WORK/results.txt" | cut -d ' ' -f 2-
    printf 'Done, %s problems. The report is %s\nPlease send it, together with the pictures next to it.\n\n' "$count" "$target/stitchwell-report.txt"
    [ "$count" -eq 0 ]
}

# At the very end, so that nothing runs if only half of this file arrived
main "$@"
