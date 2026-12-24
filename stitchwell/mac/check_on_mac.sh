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
# Projects and settings are neither read nor changed.  A disk image is used in place of a USB stick.  If the last installation has
# failed, it looks at the app which could not be installed.
#
# Nobody has to click anything, except for the questions of macOS which are listed in introduce().  It also works when the screen is
# locked or may not be recorded, then the report has fewer pictures.  The exit code is 0 if there are no problems.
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
MAX_BYTES=70000
STICK="STITCHTEST"
# How long somebody may take to answer the first question of macOS
QUESTION_SECONDS=120
# install.sh keeps an app here which it could not install
FAILED="$HOME/Library/Caches/Stitchwell-install/failed.app"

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
    local name edge='[^[:alnum:]_]'
    name="$(id -un | sed 's/[^[:alnum:]_-]/./g')"
    name="${name:-nobody}"
    # The name twice, because a match takes the space which the next one needs
    LC_ALL=C sed -e "s|$(for_sed "$WORK")|(temporary folder)|g" -e "s|$(for_sed "$HOME")|~|g" |
        LC_ALL=C sed -E -e "s/(^|$edge)$name($edge|\$)/\\1(user)\\2/g" -e "s/(^|$edge)$name($edge|\$)/\\1(user)\\2/g" |
        LC_ALL=C cut -b 1-600
}

# What a Stitchwell does which doesn't go on.  First macOS looks at it from the outside, then every thread of Python tells where it
# is, in the output of that Stitchwell.
describe_hang() {
    local pid sampler tries
    for pid in "$@"; do
        printf '\n---- process %s hangs\n' "$pid"
        rm -f "$WORK/sample.txt"
        sample "$pid" 2 -file "$WORK/sample.txt" >/dev/null 2>&1 </dev/null &
        sampler=$!
        tries=0
        while [ "$tries" -lt 20 ] && kill -0 "$sampler" 2>/dev/null; do
            tries=$((tries + 1))
            sleep 1
        done
        kill -KILL "$sampler" 2>/dev/null
        wait "$sampler" 2>/dev/null
        head -n 100 "$WORK/sample.txt" 2>/dev/null | LC_ALL=C cut -b 1-200
        echo
        kill -USR2 "$pid" 2>/dev/null
        sleep 1
    done
    # Of the one which check_finder has started
    [ ! -f "$WORK/finder/logs/output.log" ] || tail -n 80 "$WORK/finder/logs/output.log"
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
    # Everybody appends, because describe_hang writes into the same file
    : >"$output"
    "$3" >>"$output" 2>&1 </dev/null &
    job=$!
    set +m
    while kill -0 "$job" 2>/dev/null; do
        if [ "$SECONDS" -ge "$end" ]; then
            # shellcheck disable=SC2046
            describe_hang $(pgrep -g "$job" -x Stitchwell) $(cat "$SECOND_APP" 2>/dev/null) >>"$output" 2>&1
            stop_job
            printf '\n' >>"$output"
            result PROBLEM "This took more than $limit seconds and was stopped: $3. Did nobody answer a question of macOS?" >>"$output"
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
    local started=$SECONDS output="$WORK/$1.txt" mark="ok" bytes="$3"
    printf '   %-44s' "$4"
    limited "$2" "$output" "$5"
    ! grep -q '^RESULT PROBLEM' "$output" || mark="has problems"
    # The description of a hang is longer than everything else
    ! grep -q '^---- process .* hangs' "$output" || bytes=$((bytes + 15000))
    printf '%s (%s s)\n' "$mark" "$((SECONDS - started))"
    {
        printf '\n\n======== %s (%s s) ========\n' "$4" "$((SECONDS - started))"
        shorten "$output" "$bytes"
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

# If the last installation has failed, the question is why
find_app() {
    local app
    for app in "$FAILED" /Applications/Stitchwell.app "$HOME/Applications/Stitchwell.app"; do
        if [ -d "$app" ]; then
            printf '%s' "$app"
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

# macOS may ask about this folder, and then everything waits for the answer
can_write() {
    local tries=0 writer
    { : >"$1/stitchwell-report.txt"; } >/dev/null 2>&1 </dev/null &
    writer=$!
    while kill -0 "$writer" 2>/dev/null; do
        tries=$((tries + 1))
        if [ "$tries" -gt $((QUESTION_SECONDS * 5)) ]; then
            kill -KILL "$writer"
            wait "$writer" 2>/dev/null
            return 1
        fi
        sleep 0.2
    done
    wait "$writer" 2>/dev/null
}

# Asks now for the permission to write on the Desktop, not after some minutes
choose_folder() {
    local folder
    for folder in "$1" "$HOME/Desktop" "$HOME"; do
        if [ -n "$folder" ] && can_write "$folder"; then
            printf '%s' "$folder"
            return
        fi
    done
}

# Run a part of check_on_mac.py with the Python inside the app, in the process of the app
in_app() {
    # shellcheck disable=SC2086
    STITCHWELL_HOME="$WORK/home" STITCHWELL_QUIET=1 $native "$PROGRAM" \
        -c 'import runpy, sys; del sys.argv[0]; runpy.run_path(sys.argv[0], run_name="__main__")' "$CHECKS" "$@" </dev/null
}

introduce() {
    local terminal
    case "${TERM_PROGRAM:-}" in
        Apple_Terminal) terminal="Terminal" ;;
        iTerm.app) terminal="iTerm" ;;
        *) terminal="the program with this terminal" ;;
    esac
    # Without the braces bash 3.2 would take the quotation mark for a part of the name
    cat <<TEXT

Checking Stitchwell on this Mac. This takes two to five minutes and needs no password.
A window of Stitchwell opens twice and closes by itself, please don't use it.

Nobody has to click anything, except if macOS asks one of these questions:

  “${terminal}” would like to access files in your Desktop folder.
      Click Allow. The report is saved there. After two minutes without an answer it is saved in the home folder.
  “${terminal}” would like to access files on a removable volume.
      Click Allow. This is a disk image in place of a USB stick.
  “${terminal}” is requesting to bypass the system private window picker and directly access your screen and audio.
      Click Allow. It can only come if this terminal may record the screen already.
  “${terminal}” would like to record this computer’s screen and audio.
      Click Deny. This check doesn't need it.
  “Stitchwell” Not Opened. Apple could not verify “Stitchwell” is free of malware ...
      Click Done, not Move to Trash. The report says what is wrong.
  “Stitchwell” quit unexpectedly.
      Click Ignore. The report has the reason.

The words can be a little different in other versions of macOS. If something asks for a password, it isn't this check: click Cancel.

TEXT
    # macOS writes it there for everybody who has logged in
    if ioreg -n Root -d1 2>/dev/null | grep -q '"CGSSessionScreenIsLocked"=Yes'; then
        printf 'The screen of this Mac is locked. The check works anyway, but unlock it if you can: then the report has more pictures.\n\n'
    fi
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
    [ "$APP" != "$FAILED" ] || result PROBLEM "The last installation has failed, this is about the app which was not installed"
    ls -ld "$APP"
    echo "$(du -sk "$APP" | awk '{print int($1 / 1000)}') MB"
    cat "$APP/Contents/Resources/app/VERSION"
    file "$PROGRAM" "$APP/Contents/Resources/python/lib/libpython3.12.dylib"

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
    # shellcheck disable=SC2086
    if STITCHWELL_QUIET=1 $native "$PROGRAM" --self-test 2>&1 | tee "$WORK/self-test.txt"; then
        result ok "Self-test in $((SECONDS - started)) seconds: $(awk '$1 == "ok" {printf "%s%s %s s", comma, $2, $3; comma = ", "}' "$WORK/self-test.txt")"
    else
        result PROBLEM "The self-test failed: $(tail -n 1 "$WORK/self-test.txt")"
    fi
    ! grep -q 'NOTHING of cocoa.py works' "$WORK/self-test.txt" || result PROBLEM "The app starts only without its shortcuts and without files from the Finder"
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
    # That would be about this Mac, not about the app
    make_stick || { result note "Saving on a USB stick was NOT tried: macOS did not make a disk image. Please try a real stick"; return; }
    path="$(attach_stick)"
    cat "$WORK/attached.txt"
    [ -n "$path" ] || { result note "Saving on a USB stick was NOT tried: macOS did not open the disk image. Please try a real stick"; return; }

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
    if ! in_app window "$PICTURES"; then
        result PROBLEM "The app ended with an error"
    # It is the last thing before the end
    elif grep -qi '^RESULT .*with a full disk' "$WORK/window.txt"; then
        result ok "The window has closed"
    else
        result PROBLEM "The app ended before it was asked to"
    fi
}

# After Cmd+Q the app may need some seconds to save
has_ended() {
    local tries=0
    while [ "$tries" -lt 30 ] && kill -0 "$1" 2>/dev/null; do
        tries=$((tries + 1))
        sleep 0.5
    done
    ! kill -0 "$1" 2>/dev/null
}

# As if somebody opens a design with a double click: a second Stitchwell with its own folder
check_finder() {
    local home="$WORK/finder" log="$WORK/finder/logs/stitchwell.log" older pid="" tries=0 started
    mkdir -p "$home"
    in_app design "$WORK/Rose test.pes" || { result PROBLEM "There is no design to open"; return; }
    older=" $(pgrep -x Stitchwell | tr '\n' ' ') "
    echo "already open:$older"
    show open -n -a "$APP" --env STITCHWELL_HOME="$home" --env STITCHWELL_QUIET=1 "$WORK/Rose test.pes" || { result PROBLEM "macOS did not open the app"; return; }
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
        [ -z "$pid" ] || describe_hang "$pid"
    fi
    sleep 5
    in_app opened "$home"

    in_app screen "$WORK/screen.png"
    [ ! -f "$WORK/screen.png" ] ||
        sips -s format jpeg -s formatOptions 70 -Z 1600 "$WORK/screen.png" --out "$PICTURES/stitchwell-screen.jpg" >/dev/null 2>&1

    [ -n "$pid" ] || { result PROBLEM "The app is not running any more"; return; }
    started=$SECONDS
    in_app quit "$pid"
    if has_ended "$pid"; then
        result ok "The app ends after Cmd+Q, in about $((SECONDS - started)) seconds"
    else
        result PROBLEM "The app does not end after Cmd+Q"
        describe_hang "$pid"
        kill -TERM "$pid"
        has_ended "$pid" || { result PROBLEM "It does not end after a signal either"; kill -KILL "$pid"; }
    fi
    rm -f "$SECOND_APP"
    show tail -n 5 "$home/logs/output.log"
}

check_logs() {
    local folder="$HOME/Library/Logs/Stitchwell" crashes="$HOME/Library/Logs/DiagnosticReports" name file count lines=25
    # The log of an installation which has failed is the most important thing
    [ -n "$installed" ] || lines=120
    for name in install.log stitchwell.log output.log launcher.log; do
        [ -f "$folder/$name" ] || continue
        echo
        echo "---- $name: $(wc -l <"$folder/$name" | tr -d ' ') lines, the last ones are"
        tail -n "$lines" "$folder/$name" | LC_ALL=C cut -b 1-300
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

by_hand() {
    [ -z "$only" ] && [ -n "$installed" ] || return 0
    cat <<'TEXT'
Not tried here. Please do this by hand, on a Mac with a mouse or trackpad and a real USB stick:
  - Drag a photo from the Finder into the window, and one from the Photos app.
  - File > Open: choose a picture and a design.
  - Two fingers on the trackpad: move sideways and up and down, pinch to zoom.
  - Send a design to the USB stick and pull the stick out: macOS must not complain.
  - Save on the Mac, then Share: the menu with AirDrop opens at the button.
  - Print on paper in real size: the line at the bottom of the page is 5 cm (2 in) long.
  - Change something and click the red button at once. Open the app again: the change is there.
  - Double-click a design in the Finder while the app is open, and while it is closed.
  - Let the Mac sleep with the app open, wake it and go on working.
macOS may ask then whether “Stitchwell” may access files in the Downloads folder or on a removable volume: click Allow.

TEXT
}

# What needs attention comes first
summary() {
    local kind
    for kind in PROBLEM note ok; do
        grep "^RESULT $kind" "$WORK/results.txt" | cut -d ' ' -f 2-
    done
}

write_report() {
    {
        echo "Stitchwell on this Mac, $(date '+%Y-%m-%d %H:%M'), $SECONDS seconds"
        echo
        summary
        echo
        by_hand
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
    installed=
    [ ! -x "$PROGRAM" ] || [ "$APP" = "$FAILED" ] || installed=yes
    # In a terminal which runs in Rosetta macOS would take the half of the program which is for Intel processors
    native=
    [ "$(value sysctl -n sysctl.proc_translated)" != 1 ] || native="arch -arm64"

    WORK="$(mktemp -d "${TMPDIR:-/tmp}/stitchwell-check.XXXXXX")" || die "There is no place for temporary files."
    PICTURES="$WORK/pictures"
    SECOND_APP="$WORK/second-app"
    mkdir "$PICTURES" "$WORK/home"
    touch "$WORK/details.txt" "$WORK/results.txt"
    introduce
    target="$(choose_folder "$folder")"
    [ -n "$target" ] || die "The report can't be written into the home folder."
    trap finish EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    CHECKS="$(find_checks)"

    # Switches the display on, and keeps it on until this script ends
    if command -v caffeinate >/dev/null; then
        caffeinate -u -t 5 >/dev/null 2>&1 </dev/null &
        caffeinate -dis -w $$ >/dev/null 2>&1 </dev/null &
    fi

    part mac 30 4000 "This Mac" check_mac
    if [ -x "$PROGRAM" ]; then
        part app 60 5000 "The app" check_app
        part test 240 4000 "Photo, clip art, name and file (self-test)" check_self_test
        part stick 200 14000 "A disk image as a USB stick" check_stick
        part photo 60 5000 "Finding the subject of a photo" check_photo
        part window 110 6000 "The window" check_window
        # Otherwise macOS remembers the wrong one as the app for designs
        [ -z "$installed" ] || part finder 150 6000 "Opening a design from the Finder" check_finder
    else
        result PROBLEM "Stitchwell is not installed" >>"$WORK/results.txt"
    fi
    part logs 20 16000 "Logs and crash reports" check_logs

    rm -f "$target"/stitchwell-{window,page,screen,subject}.jpg
    cp "$PICTURES"/*.jpg "$target/" 2>/dev/null
    write_report
    count="$(grep -c '^RESULT PROBLEM' "$WORK/results.txt")"
    printf '\n'
    summary
    printf '\n'
    by_hand
    if [ "$count" -ne 0 ]; then
        printf 'DONE: Problems were found (%s), see the list above.\n' "$count"
    elif grep -q 'NOT tried' "$WORK/results.txt"; then
        printf 'DONE: No problems were found, but not everything was tried, see the list above.\n'
    else
        printf 'DONE: Stitchwell works on this Mac, no problems were found.\n'
    fi
    printf 'What to do next: send this report and the pictures next to it to the person who makes Stitchwell.\n   %s\n\n' \
        "$target/stitchwell-report.txt"
    [ "$count" -eq 0 ]
}

# At the very end, so that nothing runs if only half of this file arrived
main "$@"
