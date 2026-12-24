# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""USB sticks and other things of the computer.

The answers of diskutil are written by hand after its documentation and examples of other programs.  They were not recorded on the Mac of
a user, and nothing here runs diskutil, the share menu, the trash or the search for the subject of a photo.
"""

import ast
import os
import plistlib
import re
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from stitchwell import native
from stitchwell.native import Drive

GB = 1000 ** 3
Usage = namedtuple("Usage", "total used free")

STICK_LIST = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>AllDisks</key>
  <array><string>disk4</string><string>disk4s1</string></array>
  <key>AllDisksAndPartitions</key>
  <array>
    <dict>
      <key>Content</key><string>FDisk_partition_scheme</string>
      <key>DeviceIdentifier</key><string>disk4</string>
      <key>OSInternal</key><false/>
      <key>Partitions</key>
      <array>
        <dict>
          <key>Content</key><string>DOS_FAT_32</string>
          <key>DeviceIdentifier</key><string>disk4s1</string>
          <key>MountPoint</key><string>/Volumes/BROTHER</string>
          <key>Size</key><integer>15502147584</integer>
          <key>VolumeName</key><string>BROTHER</string>
        </dict>
      </array>
      <key>Size</key><integer>15502147584</integer>
    </dict>
  </array>
  <key>VolumesFromDisks</key>
  <array><string>BROTHER</string></array>
  <key>WholeDisks</key>
  <array><string>disk4</string></array>
</dict>
</plist>
"""

STICK_INFO: Dict[str, Any] = {
    "AESHardware": False, "Bootable": False, "BusProtocol": "USB", "CanBeMadeBootable": False, "Content": "DOS_FAT_32",
    "DeviceIdentifier": "disk4s1", "DeviceNode": "/dev/disk4s1", "DeviceTreePath": "IODeviceTree:/arm-io/usb-drd1", "Ejectable": True,
    "EjectableMediaAutomaticUnderSoftwareControl": False, "EjectableOnly": False, "FilesystemName": "MS-DOS FAT32",
    "FilesystemType": "msdos", "FilesystemUserVisibleName": "MS-DOS (FAT32)", "FreeSpace": 15480000000, "GlobalPermissionsEnabled": False,
    "IORegistryEntryName": "Untitled 1", "Internal": False, "MediaName": "", "MediaType": "Generic", "MountPoint": "/Volumes/BROTHER",
    "ParentWholeDisk": "disk4", "PartitionMapPartition": True, "RAIDMaster": False, "RAIDSlice": False, "Removable": True,
    "RemovableMedia": True, "RemovableMediaOrExternalDevice": True, "SMARTStatus": "Not Supported", "Size": 15502147584,
    "SolidState": False, "SystemImage": False, "TotalSize": 15502147584, "VolumeAllocationBlockSize": 8192, "VolumeName": "BROTHER",
    "VolumeSize": 0, "VolumeUUID": "8C2D9A0E-3F0B-3B3D-9D7E-6C1B6E4C7A11", "WholeDisk": False, "Writable": True, "WritableMedia": True,
    "WritableVolume": True}


class FakeMac:
    """diskutil with the sticks of a test"""

    def __init__(self, folder: Path):
        self.folder = folder
        self.disks: List[Dict[str, Any]] = []
        self.infos: Dict[str, Dict[str, Any]] = {}
        self.free: Dict[str, int] = {}
        self.commands: List[List[str]] = []
        self.eject_fails = 0
        self.slept = 0.0
        self.unplugged = False

    def plug_in(self, name: str = "BROTHER", device: str = "disk4s1", mounted: bool = True, free: int = 10 * GB, partitions: bool = True,
                extra_partitions: Optional[List[Dict[str, Any]]] = None, **info: Any) -> str:
        path = self.folder / name
        path.mkdir()
        self.free[str(path)] = free
        self.infos[device] = {**STICK_INFO, "DeviceIdentifier": device, "VolumeName": name, "MountPoint": str(path) if mounted else "", **info}
        entry = {"DeviceIdentifier": device, "Content": self.infos[device]["Content"], "VolumeName": name}
        if partitions:
            entry = {"DeviceIdentifier": device[:5], "Content": "FDisk_partition_scheme", "OSInternal": False,
                     "Partitions": [*(extra_partitions or []), entry]}
        self.disks.append(entry)
        return str(path)

    def sleep(self, seconds: float) -> None:
        self.slept += seconds

    def run(self, command: List[str], **_options: Any) -> "subprocess.CompletedProcess[bytes]":
        self.commands.append(command)
        if command[1:3] == ["list", "-plist"]:
            images = [disk for disk in self.disks if disk.get("DiskImage")]
            disks = [disk for disk in self.disks if disk not in images] if command[3:] == ["external", "physical"] else self.disks
            return subprocess.CompletedProcess(command, 0, plistlib.dumps({"AllDisksAndPartitions": disks}), b"")
        if command[1:3] == ["info", "-plist"]:
            info = self.infos.get(command[3], {"Error": True, "ErrorMessage": "Could not find disk"})
            return subprocess.CompletedProcess(command, 1 if "Error" in info else 0, plistlib.dumps(info), b"")
        if command[1] == "eject":
            self.eject_fails -= 1
            return subprocess.CompletedProcess(command, 1 if self.eject_fails >= 0 else 0, b"", b"Volume failed to eject")
        raise AssertionError(command)


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeMac:
    fake = FakeMac(tmp_path)
    monkeypatch.setattr(native, "MAC", True)
    monkeypatch.setattr(native.subprocess, "run", fake.run)
    monkeypatch.setattr(native.shutil, "disk_usage", lambda path: Usage(16 * GB, 0, fake.free[path]))
    monkeypatch.setattr(native.time, "sleep", fake.sleep)
    monkeypatch.setattr(native.os.path, "ismount", lambda _path: not fake.unplugged)
    return fake


def only_drive() -> Drive:
    found = native.drives()
    assert len(found) == 1
    return found[0]


def test_list_of_diskutil() -> None:
    assert native.mac_partitions(plistlib.loads(STICK_LIST)) == ["disk4s1"]
    assert native.mac_partitions({"AllDisksAndPartitions": []}) == []


def test_good_stick(mac: FakeMac) -> None:
    path = mac.plug_in(free=123_456_789)
    assert only_drive() == Drive(path, "BROTHER", 123, True, "")


def test_nothing_is_plugged_in(mac: FakeMac) -> None:
    assert native.drives() == []


def test_stick_without_partitions(mac: FakeMac) -> None:
    mac.plug_in(device="disk5", partitions=False, WholeDisk=True)
    assert only_drive().ok


def test_hidden_partitions_are_not_shown(mac: FakeMac) -> None:
    mac.plug_in(device="disk4s2", extra_partitions=[{"DeviceIdentifier": "disk4s1", "Content": "EFI", "Size": 209715200}])
    assert only_drive().name == "BROTHER"


def test_several_sticks(mac: FakeMac) -> None:
    mac.plug_in("BROTHER")
    mac.plug_in("PHOTOS", "disk5s1")
    assert [drive.name for drive in native.drives()] == ["BROTHER", "PHOTOS"]


def test_stick_without_a_name(mac: FakeMac) -> None:
    mac.plug_in("NO NAME", VolumeName="")
    assert only_drive().name == "USB stick"


def test_disk_image_instead_of_a_stick(mac: FakeMac, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check on a Mac without a stick.  Its own disk image must never be mixed up with something else."""
    mac.plug_in("BROTHER")
    image = mac.plug_in("STITCHTEST", "disk5s1", BusProtocol="Disk Image")
    mac.plug_in("OTHER IMAGE", "disk6s1", BusProtocol="Disk Image")
    mac.disks[1]["DiskImage"] = mac.disks[2]["DiskImage"] = True
    assert only_drive().name == "BROTHER"
    monkeypatch.setenv("STITCHWELL_TEST_STICK", image)
    assert only_drive().id == image


def test_unplugged_while_looking(mac: FakeMac) -> None:
    mac.plug_in("BROTHER")
    mac.plug_in("GONE", "disk5s1")
    mac.infos["disk5s1"] = {"Error": True, "ErrorMessage": "Could not find disk: disk5s1"}
    assert [drive.name for drive in native.drives()] == ["BROTHER"]


@pytest.mark.parametrize("info, ok, words", [
    # Sticks which are sold as 32 GB have a bit less or a bit more
    ({"TotalSize": 32_010_928_128}, True, ""),
    ({"TotalSize": 34_359_738_368}, True, ""),
    ({"TotalSize": 64_000_000_000}, True, "64 GB"),
    ({"FilesystemType": "exfat", "Content": "Windows_NTFS"}, True, "exFAT"),
    ({"FilesystemType": "ntfs", "Content": "Windows_NTFS"}, False, "Disk Utility"),
    ({"FilesystemType": "hfs", "Content": "Apple_HFS"}, False, "Disk Utility"),
    ({"FilesystemType": "", "Content": "Apple_APFS", "MountPoint": ""}, False, "Disk Utility"),
    ({"FilesystemType": "", "MountPoint": ""}, False, "Pull it out"),
    ({"WritableVolume": False}, False, "locked"),
    ({"WritableMedia": False, "WritableVolume": False}, False, "locked"),
])
def test_problems_of_sticks(mac: FakeMac, info: Dict[str, Any], ok: bool, words: str) -> None:
    mac.plug_in(**info)
    drive = only_drive()
    assert drive.ok == ok
    assert words in drive.problem
    assert bool(words) == bool(drive.problem)


def test_not_mounted(mac: FakeMac) -> None:
    mac.plug_in(mounted=False)
    drive = only_drive()
    assert not drive.ok and "can't open it" in drive.problem


def test_full_stick(mac: FakeMac) -> None:
    mac.plug_in(free=1_500_000)
    drive = only_drive()
    assert not drive.ok and "full" in drive.problem


@pytest.mark.parametrize("info, shown", [
    # A disk for backups
    ({"RemovableMedia": False, "Removable": False, "FilesystemType": "apfs", "TotalSize": 1000 * GB}, False),
    ({"RemovableMedia": False, "Removable": False, "FilesystemType": "exfat", "TotalSize": 2000 * GB}, False),
    # A fast stick, which says that it is a disk
    ({"RemovableMedia": False, "Removable": False, "FilesystemType": "msdos", "TotalSize": 32 * GB}, True),
])
def test_hard_disks_are_not_shown(mac: FakeMac, info: Dict[str, Any], shown: bool) -> None:
    mac.plug_in(**info)
    assert bool(native.drives()) == shown


def test_too_many_files(mac: FakeMac) -> None:
    folder = Path(mac.plug_in())
    (folder / "designs").mkdir()
    for number in range(199):
        (folder / ("designs" if number % 2 else ".") / f"{number}.pes").touch()
    # Things of the system, which the machine doesn't count
    (folder / ".Spotlight-V100").mkdir()
    for number in range(50):
        (folder / f"._{number}.pes").touch()
    assert only_drive().problem == ""
    (folder / "one more.pes").touch()
    drive = only_drive()
    assert drive.ok and "200" in drive.problem


def test_no_permission(mac: FakeMac, monkeypatch: pytest.MonkeyPatch) -> None:
    mac.plug_in()

    def refuse(_path: str) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(native.os, "scandir", refuse)
    drive = only_drive()
    assert not drive.ok and "System Settings" in drive.problem


def test_diskutil_does_not_work(mac: FakeMac, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 1, b"", b"error"))
    assert native.drives() == []

    def too_slow(command: List[str], **_options: Any) -> None:
        raise subprocess.TimeoutExpired(command, 20)

    monkeypatch.setattr(native.subprocess, "run", too_slow)
    assert native.drives() == []


@pytest.mark.parametrize("answer", [b"<plist><dict><key>AllDisks", plistlib.dumps({"AllDisksAndPartitions": [{"Size": 5}]}), plistlib.dumps([1, 2])])
def test_diskutil_answers_something_else(mac: FakeMac, monkeypatch: pytest.MonkeyPatch, answer: bytes) -> None:
    monkeypatch.setattr(native.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0, answer, b""))
    assert native.drives() == []


def test_a_strange_stick_does_not_hide_the_others(mac: FakeMac) -> None:
    mac.plug_in("STRANGE", "disk5s1", TotalSize="big")
    mac.plug_in("BROTHER")
    assert only_drive().name == "BROTHER"


def test_clean_and_eject(mac: FakeMac) -> None:
    folder = Path(mac.plug_in())
    for name in ("Emma.pes", "._Emma.pes", "._old.pes", "bPocket"):
        (folder / name).touch()
    mac.eject_fails = 1
    assert native.clean_and_eject(only_drive(), [str(folder / "Emma.pes")])
    # The other files are none of our business
    assert sorted(os.listdir(folder)) == ["._old.pes", "Emma.pes", "bPocket"]
    assert mac.commands[-2:] == [["/usr/sbin/diskutil", "eject", str(folder)]] * 2


def test_stick_in_use(mac: FakeMac) -> None:
    mac.plug_in()
    mac.eject_fails = 100
    assert not native.clean_and_eject(only_drive(), [])
    assert mac.eject_fails == 97 and mac.slept == 3


def test_stick_is_gone(mac: FakeMac) -> None:
    folder = Path(mac.plug_in())
    drive = only_drive()
    mac.unplugged = True
    folder.rmdir()
    mac.commands.clear()
    assert not native.clean_and_eject(drive, [str(folder / "Emma.pes")])
    assert not mac.commands and not mac.slept


def test_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answer = """{"blockdevices": [
        {"path": "/dev/sda", "label": null, "mountpoint": null, "fstype": null, "size": 500000000000, "ro": false, "rm": false, "tran": "sata",
         "children": [{"path": "/dev/sda1", "label": null, "mountpoint": "/", "fstype": "ext4", "size": 500000000000, "ro": false, "rm": false,
                       "tran": null}]},
        {"path": "/dev/sdb", "label": null, "mountpoint": null, "fstype": null, "size": 15500000000, "ro": false, "rm": true, "tran": "usb",
         "children": [{"path": "/dev/sdb1", "label": "BROTHER", "mountpoint": "%s", "fstype": "vfat", "size": 15500000000, "ro": false,
                       "rm": true, "tran": null}]}]}""" % tmp_path
    monkeypatch.setattr(native, "MAC", False)
    monkeypatch.setattr(native.shutil, "which", lambda _name: "/usr/bin/lsblk")
    monkeypatch.setattr(native.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0, answer.encode(), b""))
    drive = only_drive()
    assert (drive.id, drive.name, drive.ok, drive.problem) == (str(tmp_path), "BROTHER", True, "")


@pytest.mark.parametrize("part, usable", [(0.0, False), (0.005, False), (0.02, True), (0.5, True), (0.96, True), (0.98, False), (1.0, False)])
def test_mask_without_a_subject(part: float, usable: bool) -> None:
    mask = np.zeros((100, 100), np.uint8)
    mask.ravel()[:int(part * mask.size)] = 255
    assert (native.usable_mask(mask) is not None) == usable
    assert native.usable_mask(None) is None


def test_mask_from_pixels() -> None:
    """Rows of the mask have a gap at the end"""
    content = np.zeros((3, 8), np.float32)
    content[1, 1:3] = (1.0, 0.5)
    content[:, 5:] = 7.0

    class Address:
        def as_buffer(self, size: int) -> memoryview:
            assert size == content.nbytes
            return memoryview(content.tobytes())

    class Quartz:
        kCVPixelFormatType_OneComponent32Float, kCVPixelBufferLock_ReadOnly = 1278226534, 1
        CVPixelBufferGetPixelFormatType = staticmethod(lambda _pixels: 1278226534)
        CVPixelBufferGetWidth = staticmethod(lambda _pixels: 5)
        CVPixelBufferGetHeight = staticmethod(lambda _pixels: 3)
        CVPixelBufferGetBytesPerRow = staticmethod(lambda _pixels: 32)
        CVPixelBufferLockBaseAddress = CVPixelBufferUnlockBaseAddress = staticmethod(lambda _pixels, _flags: 0)
        CVPixelBufferGetBaseAddress = staticmethod(lambda _pixels: Address())

    assert native._pixels_of_mask(Quartz, None).tolist() == [[0] * 5, [0, 255, 127, 0, 0], [0] * 5]


def test_vision_is_started_without_a_python_dictionary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """macOS 27 raises NSInvalidArgumentException if Vision is given {} instead of no options."""
    picture = tmp_path / "photo.jpg"
    from PIL import Image
    Image.new("RGB", (40, 30), "white").save(picture)
    seen: Dict[str, Any] = {}

    class Handler:
        def initWithData_options_(self, data: Any, options: Any) -> "Handler":
            seen["options"] = options
            if options == {}:
                raise ValueError("NSInvalidArgumentException - key does not exist")
            return self

        def performRequests_error_(self, _requests: Any, _error: Any) -> Tuple[bool, None]:
            return False, None

    class Request:
        def init(self) -> "Request":
            return self

    class Vision:
        class VNImageRequestHandler:
            @staticmethod
            def alloc() -> Handler:
                return Handler()

        class VNGenerateForegroundInstanceMaskRequest:
            @staticmethod
            def alloc() -> Request:
                return Request()

    class Foundation:
        class NSData:
            @staticmethod
            def dataWithBytes_length_(data: bytes, length: int) -> bytes:
                return data[:length]

    class Pool:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_error: Any) -> None:
            return None

    monkeypatch.setattr(native, "MAC", True)
    monkeypatch.setitem(sys.modules, "Foundation", Foundation)
    monkeypatch.setitem(sys.modules, "Vision", Vision)
    monkeypatch.setitem(sys.modules, "Quartz", object())
    monkeypatch.setitem(sys.modules, "objc", type("objc", (), {"autorelease_pool": staticmethod(lambda: Pool())}))
    assert native._vision_mask(str(picture)) is None
    assert seen["options"] is None
    source = Path(native.__file__).read_text()
    assert "initWithData_options_(data, {})" not in source
    assert "initWithData_options_(data, None)" in source


@pytest.mark.skipif(sys.platform == "darwin", reason="a Mac can do this")
def test_not_a_mac(tmp_path: Path) -> None:
    picture = tmp_path / "picture.png"
    picture.touch()
    assert native.subject_mask(str(picture)) is None
    assert native.share(str(picture)) is False
    assert native.trash(str(tmp_path / "missing.png")) is False


@pytest.mark.parametrize("answer, shared", [(True, True), (False, False), (None, True)])
def test_share_menu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Optional[bool], shared: bool) -> None:
    """None: macOS has not come back from the menu, so it is still open.  An error message on top of it would be wrong."""
    path = tmp_path / "Emma.pes"
    path.touch()
    monkeypatch.setattr(native, "MAC", True)
    monkeypatch.setattr(native, "on_main_thread", lambda _function, timeout: answer)
    assert native.share(str(path)) == shared


def test_everything_is_in_the_app() -> None:
    """The app only contains the packages of requirements.in."""
    folder = Path(native.__file__).parent
    names = {"cv2": "opencv-python-headless", "PIL": "pillow", "pillow_heif": "pillow-heif", "webview": "pywebview", "lxml": "inkex",
             "werkzeug": "flask", "AppKit": "pywebview", "Foundation": "pywebview", "objc": "pywebview", "PyObjCTools": "pywebview",
             "WebKit": "pywebview", "UniformTypeIdentifiers": "pywebview", "Quartz": "pyobjc-framework-Vision", "Vision": "pyobjc-framework-Vision"}
    packages = set(re.findall(r"^[\w.-]+", (folder / "mac" / "requirements.in").read_text(), re.MULTILINE))
    missing = set()
    for path in folder.rglob("*.py"):
        if path.relative_to(folder).parts[0] in ("tests", "tools", "mac"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            modules: List[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module or ""]
            for module in {module.split(".")[0] for module in modules} - set(sys.stdlib_module_names) - {"lib", "stitchwell"}:
                if names.get(module, module) not in packages:
                    missing.add((module, path.name))
    assert not missing
