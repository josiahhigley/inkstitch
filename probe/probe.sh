#!/bin/bash
# Facts about a real Mac which can't be found out on Linux.
cd "$(dirname "$0")"
sw_vers; uname -m
echo "== USB stick (disk image with FAT32)"
hdiutil create -size 64m -fs "MS-DOS FAT32" -volname BROTHER stick.dmg >/dev/null
hdiutil attach stick.dmg
echo "test" > design.pes; xattr -w com.apple.metadata:kMDItemComment "hello" design.pes; xattr -w com.apple.quarantine "0081;0;Safari;" design.pes
cp design.pes /Volumes/BROTHER/copied.pes
cat design.pes > /Volumes/BROTHER/plain.pes
ls -la /Volumes/BROTHER
echo "== list external physical"; diskutil list -plist external physical
echo "== list external"; diskutil list -plist external
echo "== info"; diskutil info -plist /Volumes/BROTHER
dot_clean -m /Volumes/BROTHER; echo "after dot_clean"; ls -la /Volumes/BROTHER
diskutil eject /Volumes/BROTHER; ls /Volumes
echo "== python"
curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz | tar xz
UV=$PWD/uv-aarch64-apple-darwin/uv
$UV venv -q --python 3.12 env && . env/bin/activate
time $UV pip install -q pywebview==6.2.1 pyobjc-framework-Vision==13.1 pyobjc-framework-Quartz==13.1 opencv-python-headless==5.0.0.93 pillow==13.0.0 pillow-heif==1.9.0 numpy==2.2.6
curl -fsSL -o cat.png https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/chelsea.png || curl -fsSL -o cat.png https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/chelsea.png
file cat.png
python vision.py cat.png
echo "== window"
python window.py & P=$!
sleep 14; screencapture -x screen.png; ls -la screen.png; kill $P
python - <<'P'
import base64, io
from PIL import Image
image = Image.open("screen.png").convert("RGB"); print("screen", image.size)
image.thumbnail((900, 700)); out = io.BytesIO(); image.save(out, "JPEG", quality=45)
data = base64.b64encode(out.getvalue()).decode()
print("BEGIN-IMAGE"); [print(data[i:i + 3000]) for i in range(0, len(data), 3000)]; print("END-IMAGE")
P
