# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What only the computer itself can do: USB sticks, Finder, sharing, and finding the subject of a photo.

Everything works on other systems too, as far as it is possible.
"""

import json
import logging
import os
import plistlib
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, current_thread, main_thread
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, TypeVar

import numpy as np

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAC = sys.platform == "darwin"

# The PE900 is only known to read FAT32 sticks up to 32 GB.  Sticks are sold with decimal sizes, but format a bit bigger or smaller.
MAX_STICK_GB = 32
MAX_ITEMS = 200
# A design has less than 1 MB, but the machine needs some room, too
MIN_FREE_MB = 2
# USB disks bigger than this are for backups, not for embroidery machines
MAX_DISK_GB = 256

# The names which diskutil and lsblk have for the formats
FAT = {"msdos", "vfat", "fat32", "fat16", "fat"}
EXFAT = {"exfat"}
# Partitions which are not for people
HIDDEN_PARTITIONS = {"EFI", "Microsoft Reserved", "Apple_Boot", "Apple_APFS_Recovery", "Apple_partition_map", "Apple_Free"}
# Folders which the system makes on every stick
SYSTEM_ITEMS = {"System Volume Information", "$RECYCLE.BIN"}


@dataclass
class Drive:
    # the path where it can be found, for example /Volumes/BROTHER
    id: str
    name: str
    free_mb: int
    ok: bool = True
    # What is wrong with it, in one or two sentences for the user.  If ok is True this is only a hint.
    problem: str = ""


@dataclass
class Volume:
    """A partition of something which is plugged in, as the system describes it."""
    device: str
    name: str
    # empty if the system couldn't open it
    path: str
    # msdos, exfat, apfs, ...
    format: str
    size: int
    writable: bool = True
    # a stick or a card, not a hard disk
    removable: bool = True


# ---- USB sticks ----

def drives() -> List[Drive]:
    """USB sticks which are plugged in, no hard disks and no network drives."""
    try:
        volumes = list(_mac_volumes() if MAC else _linux_volumes())
    except Exception:
        # Whatever a new version of the system answers: designs can always be saved on the computer
        logger.exception("Can't list the USB sticks")
        return []
    return [_check(volume) for volume in volumes if _is_stick(volume)]


def _is_stick(volume: Volume) -> bool:
    if volume.removable:
        return True
    # Some fast sticks look like hard disks
    return volume.format in FAT | EXFAT and volume.size <= MAX_DISK_GB * 1e9


def _check(volume: Volume) -> Drive:
    """The worst problem is the one which is shown."""
    drive = Drive(volume.path or volume.device, volume.name or "USB stick", 0)
    crowded = False
    problem = _format_problem(volume)
    if not problem:
        try:
            drive.free_mb = int(shutil.disk_usage(volume.path).free / 1e6)
            problem = _space_problem(volume, drive.free_mb)
            crowded = not problem and _has_too_many_items(volume.path)
        except PermissionError:
            problem = "Stitchwell is not allowed to use this stick. Turn on Removable Volumes for Stitchwell in System Settings, " \
                      "Privacy & Security, Files & Folders."
        except OSError:
            problem = "This stick does not answer. Pull it out and plug it in again."
    drive.ok = not problem
    drive.problem = problem or _hint(volume, crowded)
    return drive


def _format_problem(volume: Volume) -> str:
    if volume.format not in FAT | EXFAT and volume.format:
        return "The machine can't read the format of this stick. Copy what you need from it, then erase it in Disk Utility with the " \
               "format MS-DOS (FAT32)."
    if not volume.path:
        return "This stick is plugged in, but your computer can't open it. Pull it out and plug it in again."
    return ""


def _space_problem(volume: Volume, free_mb: int) -> str:
    if not volume.writable:
        return "This stick is locked, so nothing can be saved on it. Look for a small switch on its side."
    if free_mb < MIN_FREE_MB:
        return "This stick is full. Move something from it to your computer, then try again."
    return ""


def _hint(volume: Volume, crowded: bool) -> str:
    """The stick can be used, but perhaps the machine doesn't like it."""
    if volume.format in EXFAT:
        return "This stick has the format exFAT. If the machine doesn't show your design, erase the stick in Disk Utility with " \
               "the format MS-DOS (FAT32)."
    if volume.size > MAX_STICK_GB * 1.08e9:
        return f"This stick has {round(volume.size / 1e9)} GB. If the machine doesn't see it, use one with {MAX_STICK_GB} GB or less."
    if crowded:
        return f"There are more than {MAX_ITEMS} files and folders on this stick. The machine may not show all of them, " \
               "so move some to your computer."
    return ""


def _has_too_many_items(path: str) -> bool:
    """Count files and folders the way the machine sees them.  Raises a PermissionError if we may not look."""
    count = 0
    # os.walk would hide errors
    folders = [path]
    while folders:
        with os.scandir(folders.pop()) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.name in SYSTEM_ITEMS:
                    continue
                count += 1
                if count > MAX_ITEMS:
                    return True
                if entry.is_dir(follow_symlinks=False):
                    folders.append(entry.path)
    return False


def _run(arguments: Sequence[str], timeout: float = 20) -> "subprocess.CompletedProcess[bytes]":
    return subprocess.run(arguments, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)


def _diskutil(*arguments: str) -> Dict[str, Any]:
    result = _run(["/usr/sbin/diskutil", arguments[0], "-plist", *arguments[1:]])
    answer: Dict[str, Any] = plistlib.loads(result.stdout)
    return answer


def _mac_volumes() -> Iterator[Volume]:
    # For check_on_mac.sh, which has no stick: the path of a disk image, which is neither external nor physical
    image = os.environ.get("STITCHWELL_TEST_STICK") or None
    for device in mac_partitions(_diskutil("list", *([] if image else ["external", "physical"]))):
        try:
            info = _diskutil("info", device)
            if info.get("Error") or image not in (None, info.get("MountPoint")):
                continue
            volume = mac_volume(info)
        except Exception as error:
            # It has just been unplugged, or it is something strange.  The others still work.
            logger.warning("Can't look at %s: %r", device, error)
            continue
        yield volume


def mac_partitions(listing: Dict[str, Any]) -> List[str]:
    """The devices with files in the answer of "diskutil list"."""
    devices = []
    for disk in listing.get("AllDisksAndPartitions", []):
        partitions = [partition for partition in disk.get("Partitions", []) if partition.get("Content") not in HIDDEN_PARTITIONS]
        # Some sticks have no partitions
        devices += [entry["DeviceIdentifier"] for entry in partitions or [disk] if not entry.get("OSInternal")]
    return devices


def mac_volume(info: Dict[str, Any]) -> Volume:
    """The answer of "diskutil info"."""
    volume_format = info.get("FilesystemType") or ""
    if not volume_format and "APFS" in info.get("Content", ""):
        volume_format = "apfs"
    return Volume(
        device=info.get("DeviceIdentifier", ""),
        name=info.get("VolumeName") or "",
        path=info.get("MountPoint") or "",
        format=volume_format.lower(),
        size=int(info.get("TotalSize") or info.get("Size") or 0),
        # "WritableVolume" is only there for volumes which are mounted
        writable=bool(info.get("WritableVolume", True)) and bool(info.get("WritableMedia", info.get("Writable", True))),
        removable=bool(info.get("RemovableMedia") or info.get("Removable")))


def _linux_volumes() -> Iterator[Volume]:
    if not shutil.which("lsblk"):
        return
    listing = json.loads(_run(["lsblk", "--json", "--bytes", "--output", "PATH,LABEL,MOUNTPOINT,FSTYPE,SIZE,RO,RM,TRAN"]).stdout or b"{}")

    def volumes(devices: List[Dict[str, Any]], usb: bool, removable: bool) -> Iterator[Volume]:
        for device in devices:
            is_usb = usb or device.get("tran") == "usb"
            is_removable = removable or bool(device.get("rm"))
            if device.get("children"):
                yield from volumes(device["children"], is_usb, is_removable)
            elif is_usb and device.get("fstype"):
                yield Volume(device["path"], device.get("label") or "", device.get("mountpoint") or "", device["fstype"],
                             int(device.get("size") or 0), not device.get("ro"), is_removable)

    yield from volumes(listing.get("blockdevices", []), False, False)


def clean_and_eject(drive: Drive, written: List[str]) -> bool:
    """Remove the hidden "._" files which macOS puts next to the written files and eject the stick.  True: safe to unplug."""
    for path in written:
        # Some machines take them for broken designs
        Path(path).with_name("._" + Path(path).name).unlink(missing_ok=True)
    if hasattr(os, "sync"):
        os.sync()
    for attempt in range(3):
        # Spotlight looks at new files for a moment
        time.sleep(attempt)
        if not os.path.ismount(drive.id):
            logger.warning("The stick is gone")
            return False
        try:
            if _eject(drive.id):
                return True
        except (OSError, subprocess.SubprocessError):
            logger.exception("Can't eject the stick")
    return False


def _eject(path: str) -> bool:
    if MAC:
        command = ["/usr/sbin/diskutil", "eject", path]
    elif shutil.which("udisksctl"):
        found = _run(["findmnt", "--noheadings", "--output", "SOURCE", "--mountpoint", path]).stdout.decode().strip()
        command = ["udisksctl", "unmount", "--no-user-interaction", "--block-device", found]
    else:
        return False
    result = _run(command, timeout=60)
    if result.returncode:
        logger.warning("%s: %s", " ".join(command), (result.stderr or result.stdout).decode(errors="replace").strip())
    return result.returncode == 0


# ---- files ----

def reveal(path: str) -> None:
    """Show a file in the Finder."""
    if MAC:
        # The stick with the file may be gone
        command = ["/usr/bin/open", "-R", path] if os.path.exists(path) else ["/usr/bin/open", os.path.dirname(path)]
    elif shutil.which("xdg-open") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        command = ["xdg-open", os.path.dirname(path)]
    else:
        return
    try:
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        logger.exception("Can't show %s", path)


def share(path: str) -> bool:
    """Open the share menu (AirDrop, Messages, Mail) for a file.  False if this isn't possible."""
    if not MAC or not os.path.isfile(path):
        return False
    try:
        # None: some versions of macOS only go on when the menu is closed, so it is open now
        return on_main_thread(lambda: _show_share_menu(path), timeout=2) is not False
    except Exception:
        logger.exception("Can't share %s", path)
        return False


# The menu disappears when nobody holds it
_share_menu: Any = None


def _show_share_menu(path: str) -> bool:
    global _share_menu
    import AppKit  # type: ignore[import-not-found]
    import Foundation  # type: ignore[import-not-found]
    app = AppKit.NSApplication.sharedApplication()
    window = app.keyWindow() or app.mainWindow() or next((window for window in app.windows() if window.isVisible()), None)
    if window is None:
        return False
    view = window.contentView()
    # at the button which was clicked
    point = view.convertPoint_fromView_(window.mouseLocationOutsideOfEventStream(), None)
    if not Foundation.NSPointInRect(point, view.bounds()):
        point = Foundation.NSMakePoint(Foundation.NSMidX(view.bounds()), Foundation.NSMidY(view.bounds()))
    _share_menu = AppKit.NSSharingServicePicker.alloc().initWithItems_([Foundation.NSURL.fileURLWithPath_(path)])
    _share_menu.showRelativeToRect_ofView_preferredEdge_(Foundation.NSMakeRect(point.x - 2, point.y - 2, 4, 4), view, Foundation.NSMinYEdge)
    return True


def on_main_thread(function: Callable[[], T], timeout: float = 5) -> Optional[T]:
    """Windows and menus of macOS only work on the main thread, but requests are answered on others.  None if it takes too long."""
    if current_thread() is main_thread():
        return function()
    from PyObjCTools import AppHelper  # type: ignore[import-not-found]
    done = Event()
    results: List[T] = []
    errors: List[Exception] = []

    def run() -> None:
        try:
            results.append(function())
        except Exception as error:
            errors.append(error)
        done.set()

    AppHelper.callAfter(run)
    if not done.wait(timeout):
        return None
    if errors:
        raise errors[0]
    return results[0]


def trash(path: str) -> bool:
    """Move a file to the trash of the system."""
    if not os.path.exists(path):
        return False
    try:
        if MAC:
            import Foundation
            moved, _new_place, error = Foundation.NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(
                Foundation.NSURL.fileURLWithPath_(path), None, None)
            if not moved:
                logger.warning("Can't move %s to the trash: %s", path, error)
            return bool(moved)
        return bool(shutil.which("gio")) and _run(["gio", "trash", path]).returncode == 0
    except Exception:
        logger.exception("Can't move %s to the trash", path)
        return False


# ---- photos ----

# Bigger pictures only take longer
MASK_SIZE = 2048
# A subject which is hardly there or fills everything is a mistake
MIN_SUBJECT, MAX_SUBJECT = 0.01, 0.97
# It needs a lot of memory, so only one at a time
_vision_lock = Lock()


def subject_mask(path: str) -> Optional[np.ndarray]:
    """The subject of a photo as a mask with the size of the (upright) picture, 0 to 255.  None if the system can't do this."""
    if not MAC:
        return None
    try:
        with _vision_lock:
            return usable_mask(_vision_mask(path))
    except Exception:
        logger.exception("Can't find the subject of %s", path)
        return None


def usable_mask(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    if mask.ndim != 2 or mask.dtype != np.uint8 or not mask.size:
        logger.warning("The mask of the subject can't be used: %s %s", mask.shape, mask.dtype)
        return None
    return mask if MIN_SUBJECT <= float(np.mean(mask > 127)) <= MAX_SUBJECT else None


def _vision_mask(path: str) -> Optional[np.ndarray]:
    """Apple's "lift subject from background", all subjects together.  It needs macOS 14 and no internet."""
    import Foundation
    import objc  # type: ignore[import-not-found]
    import Quartz  # type: ignore[import-not-found]
    import Vision  # type: ignore[import-not-found]
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image)
        size = upright.size
        upright.thumbnail((MASK_SIZE, MASK_SIZE))
        buffer = BytesIO()
        upright.convert("RGB").save(buffer, "JPEG", quality=95)
    picture = buffer.getvalue()

    with objc.autorelease_pool():
        data = Foundation.NSData.dataWithBytes_length_(picture, len(picture))
        # macOS 27 copies these options and removes keys.  A Python {} is a proxy which then raises "key does not exist".
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        request = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
        done, error = handler.performRequests_error_([request], None)
        if not done:
            logger.warning("The subject of the photo could not be found: %s", error)
            return None
        if not request.results():
            return None
        found = request.results()[0]
        pixels, error = found.generateScaledMaskForImageForInstances_fromRequestHandler_error_(found.allInstances(), handler, None)
        if pixels is None:
            logger.warning("The subject of the photo could not be cut out: %s", error)
            return None
        mask = _pixels_of_mask(Quartz, pixels)
    if abs(mask.shape[1] * upright.height - mask.shape[0] * upright.width) > 2 * max(upright.size):
        raise ValueError(f"The mask has the size {mask.shape[1]}x{mask.shape[0]} instead of {upright.width}x{upright.height}")
    return np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.BILINEAR))


def _pixels_of_mask(Quartz: Any, pixels: Any) -> np.ndarray:
    """One float from 0 to 1 for each pixel, rows can have a gap at the end"""
    if Quartz.CVPixelBufferGetPixelFormatType(pixels) != Quartz.kCVPixelFormatType_OneComponent32Float:
        raise ValueError("Unknown format of the mask")
    width, height = Quartz.CVPixelBufferGetWidth(pixels), Quartz.CVPixelBufferGetHeight(pixels)
    row = Quartz.CVPixelBufferGetBytesPerRow(pixels)
    if Quartz.CVPixelBufferLockBaseAddress(pixels, Quartz.kCVPixelBufferLock_ReadOnly):
        raise ValueError("The mask can't be read")
    try:
        address = Quartz.CVPixelBufferGetBaseAddress(pixels)
        content = bytes(address.as_buffer(row * height))
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(pixels, Quartz.kCVPixelBufferLock_ReadOnly)
    rows = np.frombuffer(content, np.uint8).reshape(height, row)[:, :4 * width]
    mask = np.nan_to_num(np.ascontiguousarray(rows).view(np.float32))
    return np.asarray(np.clip(mask * 255, 0, 255), dtype=np.uint8)
