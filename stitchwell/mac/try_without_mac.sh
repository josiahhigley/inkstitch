#!/bin/bash
# Runs install.sh on Linux as if it were a Mac, for both processors, and checks the finished apps:
#
#   bash stitchwell/mac/try_without_mac.sh <folder for the results> [arm64 | x86_64]
#
# Needs Python 3.12 as python3.12 (or in PYTHON).  The app itself can't run here, and codesign is only pretended.
set -euo pipefail

source="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$1"
result="$(cd "$1" && pwd)"
python="$(command -v "${PYTHON:-python3.12}")"

fake="$result/fake mac/bin"
mkdir -p "$fake"
stub() {
    printf '#!/bin/bash\n%s\n' "$2" >"$fake/$1"
    chmod 755 "$fake/$1"
}
# shellcheck disable=SC2016
{
    stub uname 'case "$1" in -s) echo Darwin ;; -m) echo "$FAKE_ARCHITECTURE" ;; esac'
    stub sw_vers 'echo "${FAKE_MACOS:-15.7}"'
    stub sysctl 'exit 1'
    stub id 'echo "${FAKE_USER:-501}"'
    stub codesign 'echo "codesign $*"; exit "${FAKE_CODESIGN:-0}"'
    stub xattr 'exit 0'
    stub open 'echo "open $*"'
    stub pgrep 'exit 1'
}

for architecture in ${2:-arm64 x86_64}; do
    # The name of her folder can have a space
    home="$result/fake mac/Users/Emma $architecture"
    mkdir -p "$home"
    PATH="$fake:$PATH" HOME="$home" FAKE_ARCHITECTURE="$architecture" STITCHWELL_TEST_PYTHON="$python" \
        bash "$source/stitchwell/mac/install.sh" --source "$source" --to "$home/Applications"
    "$python" -I "$source/stitchwell/mac/check_app.py" "$home/Applications/Stitchwell.app" "$architecture"
done
