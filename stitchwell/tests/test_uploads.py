# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import errno
import json
import os
import struct
import time
import warnings
import zlib
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageCms

from stitchwell import uploads as uploads_module
from stitchwell.uploads import PICTURE_EXTENSIONS, Received, Uploads, clean_svg, find_kind, prepared_picture

from .helpers import FolderTest, design_bytes, picture_bytes, zip_bytes


class UploadsTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        self.uploads = Uploads(self.folder)

    def add(self, name: str, content: bytes) -> Received:
        return self.uploads.receive([(name, content)])

    def error(self, name: str, content: bytes) -> str:
        received = self.add(name, content)
        self.assertEqual(received.files, [])
        self.assertEqual(received.errors[0]["name"], name.split("/")[-1])
        message = received.errors[0]["error"]
        for word in ("Error", "Traceback", str(self.folder), "None"):
            self.assertNotIn(word, message)
        return message


class PictureTest(UploadsTest):
    def test_formats(self) -> None:
        for name, image_format, mode in (("a.JPG", "JPEG", "RGB"), ("a.jpeg", "JPEG", "CMYK"), ("a.png", "PNG", "RGBA"), ("a.gif", "GIF", "P"),
                                         ("a.webp", "WEBP", "RGB"), ("a.TIFF", "TIFF", "RGB"), ("a.bmp", "BMP", "RGB"), ("a.png", "PNG", "L"),
                                         ("a.png", "PNG", "1"), ("a.HEIC", "HEIF", "RGB")):
            with self.subTest(name=name, mode=mode):
                file = self.add(name, picture_bytes((300, 200), image_format, mode)).files[0]
                self.assertEqual((file.name, file.type, file.width, file.height, file.note), ("a", "picture", 300, 200, ""))
                with Image.open(self.uploads.picture(file.id)) as image:
                    self.assertEqual((image.size, image.mode), ((300, 200), "RGB"))
                    if image_format not in ("JPEG", "HEIF", "WEBP"):
                        self.assertEqual(image.format, "PNG")
                    if mode in ("RGB", "RGBA", "P"):
                        red = np.array(image.convert("RGB"))[100, 80].astype(int)
                        self.assertLess(np.abs(red - (217, 43, 58)).max(), 30 if mode == "P" else 12, name)
                with Image.open(self.uploads.thumbnail(file.id)) as image:
                    self.assertEqual(image.format, "PNG")

    def test_wrong_extension(self) -> None:
        self.assertTrue(self.add("photo.png", picture_bytes(image_format="JPEG")).files[0].id.endswith(".jpg"))
        self.assertTrue(self.add("photo", picture_bytes()).files[0].id.endswith(".png"))
        self.assertTrue(self.add("rose.dst", design_bytes(30, 20)).files[0].id.endswith(".pes"))
        self.assertTrue(self.add("rose.jpg", design_bytes(30, 20)).files[0].id.endswith(".pes"))

    def test_photo_is_turned_upright(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6
        file = self.add("phone.jpg", picture_bytes((300, 200), "JPEG", exif=exif)).files[0]
        self.assertEqual((file.width, file.height), (200, 300))
        with Image.open(self.uploads.picture(file.id)) as image:
            self.assertEqual(image.size, (200, 300))
            self.assertNotIn(0x0112, image.getexif())
            # the red bar was on the left, now it is at the top
            red, _green, blue = np.array(image)[75, 100].astype(int)
            self.assertGreater(red, blue + 80)

    def test_big_photos_get_smaller(self) -> None:
        file = self.add("big.jpg", picture_bytes((4032, 3024), "JPEG")).files[0]
        self.assertEqual((file.width, file.height), (4032, 3024))
        with Image.open(self.uploads.picture(file.id)) as image:
            self.assertEqual(image.size, (2400, 1800))

    def test_pixels_stay_as_they_are(self) -> None:
        noise = Image.fromarray(np.random.default_rng(1).integers(0, 255, (200, 300, 3), dtype=np.uint8))
        for image_format, options in (("JPEG", {"quality": 60}), ("PNG", {}), ("BMP", {}), ("WEBP", {"quality": 60}), ("TIFF", {})):
            with self.subTest(image_format):
                content = BytesIO()
                noise.save(content, image_format, **options)
                file = self.add("noise", content.getvalue()).files[0]
                with Image.open(content) as before, Image.open(self.uploads.picture(file.id)) as after:
                    np.testing.assert_array_equal(np.array(before.convert("RGB")), np.array(after))
                if image_format in ("JPEG", "PNG"):
                    self.assertEqual(self.uploads.picture(file.id), self.folder / file.id, "it doesn't need a copy")

    def test_turned_photo_loses_nothing(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6
        content = picture_bytes((300, 200), "JPEG", exif=exif)
        with Image.open(BytesIO(content)) as before, Image.open(self.uploads.picture(self.add("phone.jpg", content).files[0].id)) as after:
            np.testing.assert_array_equal(np.array(before.transpose(Image.Transpose.ROTATE_270)), np.array(after))

    def test_colors_of_a_smaller_photo_are_not_mixed(self) -> None:
        # red and blue lines, which usual JPEG files would turn into violet
        lines = np.zeros((40, 3000, 3), dtype=np.uint8)
        lines[:, :, 0], lines[:, 1500:, 2], lines[:, 1500:, 0] = 255, 255, 0
        content = BytesIO()
        Image.fromarray(lines).save(content, "JPEG", quality=100, subsampling=0)
        with Image.open(self.uploads.picture(self.add("lines.jpg", content.getvalue()).files[0].id)) as image:
            self.assertEqual((image.size, image.format), ((2400, 32), "JPEG"))
            self.assertEqual([part[1:3] for part in image.layer], [(1, 1)] * 3)  # type: ignore[attr-defined]
            for x, color in ((1150, (255, 0, 0)), (1250, (0, 0, 255))):
                np.testing.assert_allclose(np.array(image)[16, x], color, atol=6)

    def test_kind(self) -> None:
        rows, columns = np.mgrid[0:300, 0:400].astype(float)
        random = np.random.default_rng(2)
        photo = sum(np.sin(rows / 300 * a + columns / 400 * b)[..., None] * random.uniform(10, 40, 3) for a, b in random.uniform(2, 30, (12, 2)))
        content = BytesIO()
        Image.fromarray((np.asarray(photo) + 128 + random.normal(0, 8, (300, 400, 3))).clip(0, 255).astype(np.uint8)).save(content, "JPEG")
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect x="20" y="40" width="50" height="30" fill="red"/></svg>'
        for name, data, kind in (("beach.jpg", content.getvalue(), "photo"), ("logo.png", picture_bytes(), "flat"), ("logo.svg", svg, "flat")):
            with self.subTest(name):
                self.assertEqual(self.add(name, data).files[0].kind, kind)
        self.assertEqual(self.add("rose.pes", design_bytes(30, 20)).files[0].kind, "")

    def test_empty_margin(self) -> None:
        # the helper leaves 10 % free on all sides
        np.testing.assert_allclose(self.add("logo.png", picture_bytes()).files[0].content, (0.1, 0.1, 0.9, 0.9), atol=0.03)
        image = Image.new("RGBA", (200, 100))
        image.paste((255, 0, 0, 255), (20, 50, 100, 100))
        content = BytesIO()
        image.save(content, "PNG")
        np.testing.assert_allclose(self.add("sticker.png", content.getvalue()).files[0].content, (0.1, 0.5, 0.5, 1), atol=0.03)

    def test_pictures_of_the_first_version(self) -> None:
        file = self.add("logo.png", picture_bytes()).files[0]
        info = self.folder / "info" / f"{file.id}.json"
        old = {key: value for key, value in json.loads(info.read_text()).items() if key not in ("kind", "content")}
        info.write_text(json.dumps(old))
        self.assertEqual(Uploads(self.folder).info(file.id), file)

    def test_transparency_stays(self) -> None:
        image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (20, 20, 80, 80))
        buffer = BytesIO()
        image.save(buffer, "PNG")
        file = self.add("sticker.png", buffer.getvalue()).files[0]
        with Image.open(self.uploads.picture(file.id)) as result:
            pixels = np.array(result)
        self.assertEqual((pixels[5, 5, 3], pixels[50, 50].tolist()), (0, [255, 0, 0, 255]))

    def test_16_bits(self) -> None:
        values = np.linspace(0, 65535, 100 * 100).reshape(100, 100).astype(np.uint16)
        buffer = BytesIO()
        Image.fromarray(values).save(buffer, "PNG")
        file = self.add("scan.png", buffer.getvalue()).files[0]
        with Image.open(self.uploads.picture(file.id)) as image:
            pixels = np.array(image)
        self.assertEqual((pixels.min(), pixels.max()), (0, 255))
        self.assertLess(abs(int(pixels[50, 0, 0]) - 127), 3)

    def test_color_profile(self) -> None:
        image = Image.new("RGB", (50, 50), (200, 30, 30))
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        buffer = BytesIO()
        image.save(buffer, "PNG", icc_profile=profile)
        file = self.add("a.png", buffer.getvalue()).files[0]
        with Image.open(self.uploads.picture(file.id)) as result:
            self.assertLess(np.abs(np.array(result)[25, 25].astype(int) - (200, 30, 30)).max(), 3)
        buffer = BytesIO()
        image.save(buffer, "PNG", icc_profile=b"not a profile")
        self.assertEqual(len(self.add("b.png", buffer.getvalue()).files), 1)

    def test_broken_pictures(self) -> None:
        jpeg = picture_bytes((800, 600), "JPEG")
        self.assertIn("damaged", self.error("half.jpg", jpeg[:len(jpeg) // 2]))
        self.assertIn("damaged", self.error("noise.png", b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4))
        self.assertIn("empty", self.error("empty.jpg", b""))
        self.assertIn("too small", self.error("icon.png", picture_bytes((8, 8))))
        self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])

    def test_full_disk(self) -> None:
        for name, content in (("dog.png", picture_bytes()), ("rose.pes", design_bytes(20, 20))):
            with self.subTest(name), patch("os.replace", side_effect=OSError(errno.ENOSPC, "full")), \
                    patch.object(Path, "write_bytes", side_effect=OSError(errno.ENOSPC, "full")):
                self.assertEqual(self.error(name, content), "Your disk is full. Make some room and try again.")

    def test_picture_which_would_be_gigantic(self) -> None:
        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        for size in (12000, 60000):
            header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
            content = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(1000))) + chunk(b"IEND", b"")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                self.assertIn("too large", self.error("bomb.png", content))

    def test_programs_are_not_started(self) -> None:
        # Pillow would give this to Ghostscript
        self.assertIn("export it as PNG", self.error("drawing.eps", b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\nshowpage\n"))


class SvgTest(UploadsTest):
    def test_scripts_and_links_are_removed(self) -> None:
        svg = b'''<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY color "#ff0000">]>
            <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 40 20" onload="alert(1)">
            <style>@import url(http://example.com/a.css); .a { fill: url(#g); stroke: url(http://example.com/b) }</style>
            <script>alert(2)</script><foreignObject><body xmlns="http://www.w3.org/1999/xhtml"/></foreignObject>
            <a xlink:href="javascript:alert(3)"><rect width="10" height="10" fill="&color;"/></a>
            <image xlink:href="http://example.com/c.png" width="5" height="5"/><use xlink:href="#x"/></svg>'''
        file = self.add("Logo.SVG", svg).files[0]
        self.assertEqual((file.name, file.type, file.width, file.height), ("Logo", "picture", 200, 100))
        content = self.uploads.picture(file.id).read_text()
        for text in ("script", "alert", "example.com", "foreignObject", "ENTITY", "onload"):
            self.assertNotIn(text, content)
        self.assertIn('fill="#ff0000"', content)
        self.assertIn('href="#x"', content)
        self.assertIn("url(#g)", content)

    def test_files_of_the_computer_stay_secret(self) -> None:
        (self.folder / "secret.txt").write_text("the secret")
        svg = f'''<!DOCTYPE svg [<!ENTITY x SYSTEM "file://{self.folder}/secret.txt">]>
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><text>&x;</text></svg>'''
        received = self.add("a.svg", svg.encode())
        for file in received.files:
            self.assertNotIn("the secret", self.uploads.picture(file.id).read_text())

    def test_entities_which_grow(self) -> None:
        entities = '<!ENTITY a0 "aaaaaaaaaa">' + "".join(f'<!ENTITY a{n} "{f"&a{n - 1};" * 10}">' for n in range(1, 11))
        svg = f'<!DOCTYPE svg [{entities}]><svg xmlns="http://www.w3.org/2000/svg"><text>&a10;</text></svg>'
        started = time.monotonic()
        self.assertIn("SVG", self.error("laughs.svg", svg.encode()))
        self.assertLess(time.monotonic() - started, 5)

    def test_photo_in_an_svg(self) -> None:
        photo = b64encode(picture_bytes()).decode()
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 300 200">
            <defs><clipPath id="c"><rect width="300" height="200"/></clipPath></defs>
            <g clip-path="url(#c)"><image width="300" height="200" xlink:href="data:image/png;base64,{photo}"/></g></svg>'''
        file = self.add("Poster.svg", svg.encode()).files[0]
        self.assertEqual((file.name, file.id[-4:], file.width), ("Poster", ".png", 300))

    def test_broken(self) -> None:
        self.assertIn("damaged", self.error("a.svg", b"<svg><path"))
        with self.assertRaises(uploads_module.UploadError):
            clean_svg(b"<html/>")


class DesignTest(UploadsTest):
    def test_design(self) -> None:
        file = self.add("Rose Garden.PES", design_bytes(40, 30, ["#ed171f", "#0a55a3"])).files[0]
        self.assertEqual((file.name, file.type, file.width, file.height, file.colors, file.note),
                         ("Rose Garden", "design", 40, 30, ["#ed171f", "#0a55a3"], ""))
        self.assertGreater(file.stitches, 400)
        with Image.open(self.uploads.thumbnail(file.id)) as image:
            self.assertEqual((image.format, max(image.size) <= 512), ("PNG", True))
        self.assertEqual(self.uploads.info(file.id), file)

    def test_colors_are_made_up_for_files_without_colors(self) -> None:
        file = self.add("rose.dst", design_bytes(40, 30, ["#ed171f", "#0a55a3", "#00ff00"], "dst")).files[0]
        self.assertEqual(len(set(file.colors)), 3)
        self.assertIn("DST files have no colors", file.note)
        # always the same ones
        again = Uploads(self.folder / "other").receive([("b.dst", design_bytes(40, 30, ["#ed171f", "#0a55a3", "#00ff00"], "dst"))]).files[0]
        self.assertEqual(again.colors, file.colors)

    def test_same_file_twice(self) -> None:
        content = design_bytes(40, 30)
        first, second = self.add("a.pes", content).files[0], self.add("Emma's rose.pes", content).files[0]
        self.assertEqual((first.id, second.name), (second.id, "Emma's rose"))
        self.assertEqual(self.uploads.info(first.id).name, "Emma's rose")

    def test_what_can_not_be_used(self) -> None:
        for name, content, expected in (
                ("rose.emb", b"\xd0\xcf\x11\xe0" + bytes(2000), "Wilcom"), ("font.bx", bytes(100), "Embrilliance"),
                ("a.pdf", b"%PDF-1.7 ...", "PDF"), ("rose.pes", b"%PDF-1.7 ...", "PDF"), ("a.rar", b"Rar!\x1a\x07\x00", "Unpack"),
                ("rose.pes", b"<!DOCTYPE html><html><body>Please log in</body></html>", "web page"), ("notes.txt", b"hello", "can't use"),
                ("rose.pes", b"#PES0060" + bytes(20), "damaged"), ("rose.pes", bytes(range(256)) * 20, "damaged"),
                ("letter.docx", zip_bytes({"word/document.xml": b"<x/>"}), "Word"), ("movie.mov", bytes(500), "can't use")):
            with self.subTest(name=name, start=content[:10]):
                self.assertIn(expected, self.error(name, content))

    def test_cut_off_designs(self) -> None:
        content = design_bytes(40, 30)
        for length in range(4, len(content), 97):
            received = self.add("cut.pes", content[:length])
            self.assertEqual(len(received.files) + len(received.errors), 1)

    def test_names_do_no_harm(self) -> None:
        for name in ("../../etc/passwd.pes", "/tmp/x.pes", "a\\b\\rose.pes", "x\x00y.pes", "..", "", "<b>.pes", "é" * 300 + ".pes"):
            received = self.add(name, design_bytes(20, 20))
            self.assertEqual(len(received.files), 1, name)
            self.assertNotIn("/", received.files[0].name)
            self.assertLessEqual(len(received.files[0].name), 80)
        self.assertEqual(len([path for path in self.folder.iterdir() if path.is_file()]), 1)

    def test_ids_from_outside(self) -> None:
        (self.folder / "secret.pes").write_bytes(b"x")
        for file_id in ("../secret.pes", "secret.pes", "info", "", ".", "..", "a" * 32 + ".pes", "info/x.json"):
            with self.assertRaises(FileNotFoundError):
                self.uploads.path(file_id)


class ZipTest(UploadsTest):
    def test_biggest_size_which_fits(self) -> None:
        content = zip_bytes({
            "Rose/PES/Rose 4x4.pes": design_bytes(90, 95), "Rose/PES/Rose 5x7.pes": design_bytes(120, 170),
            "Rose/PES/Rose 6x10.pes": design_bytes(150, 240),
            "Rose/DST/Rose 5x7.dst": design_bytes(120, 170, extension="dst"), "Rose/JEF/Rose 5x7.jef": design_bytes(120, 170, extension="jef"),
            "Rose/Rose.jpg": picture_bytes(image_format="JPEG"), "Rose/Read me.txt": b"Thank you",
            "__MACOSX/Rose/PES/._Rose 5x7.pes": b"\x00\x05\x16\x07" + bytes(100), "Rose/PES/._Rose 4x4.pes": bytes(100), "Rose/.DS_Store": bytes(10)})
        received = self.add("Rose.zip", content)
        self.assertEqual(received.errors, [])
        [file] = received.files
        self.assertEqual((file.name, file.type, file.width, file.height, file.id[-4:]), ("Rose", "design", 120, 170, ".pes"))
        self.assertIn("biggest of 3 sizes", file.note)

    def test_sizes_only_in_folders(self) -> None:
        received = self.add("a.zip", zip_bytes({"4x4/Bear.PES": design_bytes(80, 80), "5x7/Bear.PES": design_bytes(110, 150)}))
        self.assertEqual([(file.name, file.width) for file in received.files], [("Bear", 110)])

    def test_wide_designs_fit_turned(self) -> None:
        received = self.add("a.zip", zip_bytes({"b_4x4.pes": design_bytes(80, 60), "b_5x7.pes": design_bytes(170, 120)}))
        self.assertEqual([file.width for file in received.files], [170])

    def test_nothing_fits(self) -> None:
        received = self.add("a.zip", zip_bytes({"b 6x10.pes": design_bytes(150, 200), "b 8x12.pes": design_bytes(190, 280)}))
        self.assertEqual([file.width for file in received.files], [150])
        self.assertIn("bigger than your hoop", received.files[0].note)

    def test_several_designs(self) -> None:
        received = self.add("Farm.zip", zip_bytes({f"Farm/{name}{size}.{extension}": design_bytes(width, 60, extension=extension)
                                                   for name in ("Cow", "Pig", "Hen 1", "Hen 2") for size, width in (("_4x4", 80), ("_5x7", 110))
                                                   for extension in ("pes", "exp")}))
        self.assertEqual(sorted((file.name, file.width) for file in received.files), [("Cow", 110), ("Hen 1", 110), ("Hen 2", 110), ("Pig", 110)])

    def test_zip_files_in_a_zip_file(self) -> None:
        inner = {extension: zip_bytes({f"Star.{extension}": design_bytes(60, 60, extension=extension)}) for extension in ("pes", "dst")}
        received = self.add("Star.zip", zip_bytes({"Star_PES.zip": inner["pes"], "Star_DST.zip": inner["dst"]}))
        self.assertEqual([(file.name, file.id[-4:]) for file in received.files], [("Star", ".pes")])

    def test_other_format_if_there_is_no_pes(self) -> None:
        received = self.add("a.zip", zip_bytes({"b.dst": design_bytes(60, 60, extension="dst"), "b.vp3": design_bytes(60, 60, extension="vp3")}))
        self.assertEqual([file.id[-4:] for file in received.files], [".vp3"])
        received = self.add("a.zip", zip_bytes({"b.pes": b"#PES0060 broken", "b.jef": design_bytes(60, 60, extension="jef")}))
        self.assertEqual([file.id[-4:] for file in received.files], [".jef"])

    def test_pictures_only_if_there_are_no_designs(self) -> None:
        received = self.add("a.zip", zip_bytes({"one.png": picture_bytes(), "two.jpg": picture_bytes(image_format="JPEG"), "x.txt": b"x"}))
        self.assertEqual([(file.name, file.type) for file in received.files], [("one", "picture"), ("two", "picture")])

    def test_what_can_not_be_used(self) -> None:
        self.assertIn("no designs", self.error("a.zip", zip_bytes({"readme.txt": b"x"})))
        self.assertIn("Wilcom", self.error("a.zip", zip_bytes({"rose.emb": b"x"})))
        self.assertIn("damaged", self.error("a.zip", zip_bytes({"b.pes": design_bytes(60, 60)})[:300]))
        many = {f"letter {number}.pes": design_bytes(20, 20) for number in range(30)}
        self.assertIn("30 different designs", self.error("a.zip", zip_bytes(many)))

    def test_password(self) -> None:
        content = bytearray(zip_bytes({"b.pes": design_bytes(60, 60)}))
        for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
            content[content.index(signature) + offset] |= 1
        self.assertIn("password", self.error("a.zip", bytes(content)))

    def test_bomb(self) -> None:
        buffer = BytesIO()
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            archive.writestr("rose.pes", bytes(200_000_000))
        self.assertLess(len(buffer.getvalue()), 300_000)
        started = time.monotonic()
        self.assertIn("too big", self.error("bomb.zip", buffer.getvalue()))
        self.assertLess(time.monotonic() - started, 5)

    def test_names_in_a_zip_file(self) -> None:
        received = self.add("a.zip", zip_bytes({"../../../evil.pes": design_bytes(30, 30), "/etc/x/Fée.pes": design_bytes(35, 30)}))
        self.assertEqual(sorted(file.name for file in received.files), ["Fée", "evil"])
        self.assertFalse((self.folder.parent / "evil.pes").exists())


class SeveralFilesTest(UploadsTest):
    def test_one_bad_file_does_not_stop_the_others(self) -> None:
        received = self.uploads.receive([("a.png", picture_bytes()), ("b.txt", b"x"), ("c.pes", design_bytes(30, 30))])
        self.assertEqual([file.name for file in received.files], ["a", "c"])
        self.assertEqual([error["name"] for error in received.errors], ["b.txt"])

    def test_the_same_design_in_all_formats(self) -> None:
        files = [(f"rose.{extension}", design_bytes(30, 30, extension=extension)) for extension in ("dst", "exp", "pes", "jef")]
        received = self.uploads.receive(files + [("rose.png", picture_bytes()), ("._rose.pes", bytes(80))])
        self.assertEqual(([file.id[-4:] for file in received.files], received.errors), ([".pes"], []))


class CleaningTest(UploadsTest):
    def test_only_old_unused_files_are_removed(self) -> None:
        files = [self.add(f"{size}.pes", design_bytes(size, 30)).files[0] for size in (20, 30, 40)]
        for file in files:
            self.uploads.thumbnail(file.id)
        old = time.time() - 100 * 86400
        for file in files[:2]:
            os.utime(self.folder / file.id, (old, old))
        self.assertEqual(self.uploads.remove_unused({files[0].id}, 60), [files[1].id])
        self.assertEqual({path.name for path in self.folder.iterdir() if path.is_file()}, {files[0].id, files[2].id})
        self.assertFalse(list((self.folder / "cache").glob(f"{files[1].id}*")))
        # what is used again isn't old any more
        os.utime(self.folder / files[0].id, (old, old))
        self.add("again.pes", design_bytes(20, 30))
        self.assertEqual(self.uploads.remove_unused(set(), 60), [])


class KindTest(UploadsTest):
    def test_extensions_for_the_page(self) -> None:
        for extension in ("jpg", "png", "heic", "svg", "webp"):
            self.assertIn(extension, PICTURE_EXTENSIONS)
        self.assertEqual(find_kind("x", b"#PES0060"), "pes")

    def test_prepared_picture_of_a_plain_path(self) -> None:
        path = self.folder / "picture.png"
        path.write_bytes(picture_bytes())
        self.assertTrue(prepared_picture(str(path)).endswith(".png"))
        self.assertEqual(prepared_picture("x.svg"), "x.svg")
        self.assertIsInstance(json.dumps(PICTURE_EXTENSIONS), str)
