#!/bin/bash
# Builds "launcher" (arm64 and Intel in one file) from launcher.c, on Linux or a Mac, without Xcode:
#   python3 -m pip install ziglang
#   bash stitchwell/mac/build_launcher.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export ZIG_GLOBAL_CACHE_DIR="$work/cache" ZIG_LOCAL_CACHE_DIR="$work/cache"

for arch in arm64 x86_64; do
    # The same Python as in the app, only for its header files.  They are different for each architecture.
    url="$(sed -n 2p "downloads-$arch.txt" | cut -d' ' -f3)"
    mkdir "$work/$arch"
    curl -fsSL "$url" | tar -xz -C "$work/$arch" python/include
    target="${arch/arm64/aarch64}"
    python3 -m ziglang cc -target "$target-macos.14.0" -O2 -Wall -Wextra -Wno-unused-parameter -s \
        -I "$work/$arch/python/include/python3.12" -o "$work/launcher-$arch" launcher.c
done
# The linker signs arm64 and leaves x86_64 unsigned.  codesign on macOS 27 refuses that mixed file.
python3 join_launcher.py "$work/launcher-arm64" "$work/launcher-x86_64" launcher
chmod 755 launcher
