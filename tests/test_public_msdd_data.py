"""Verify public access terms, archive boundaries and resumable byte identity."""

import fcntl
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from daiyi_grinding import public_metal_data as data
from daiyi_grinding import public_msdd_baseline as msdd_baseline
from daiyi_grinding import public_msdd_data as msdd


class Response(io.BytesIO):
    """A bounded public range response, with no network or credentials."""

    def __init__(self, raw, start, last, total, fail_after_one_byte=False):
        super().__init__(raw)
        self.status = 206
        self.headers = {"Content-Range": f"bytes {start}-{last}/{total}"}
        self.fail_after_one_byte = fail_after_one_byte
        self.calls = 0

    def read(self, size=-1):
        self.calls += 1
        if self.fail_after_one_byte and self.calls > 1:
            raise ConnectionError("simulated interrupted transfer")
        return super().read(1 if self.fail_after_one_byte else size)


class PublicMSDDTests(unittest.TestCase):
    def test_concurrent_range_writers_are_rejected_before_network_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "msdd.download.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(
                    msdd.urllib.request,
                    "urlopen",
                    side_effect=AssertionError("must not connect"),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "Another MSDD transfer"
                    ):
                        msdd.download_in_ranges(
                            root, "https://publisher/archive"
                        )

    def test_views_with_different_labels_share_one_capture_split(self):
        rows = [
            {
                "record_id": "a",
                "capture_group": "capture-1",
                "pixel_sha256": "pa",
                "sha256": "a",
                "label": 0,
            },
            {
                "record_id": "b",
                "capture_group": "capture-1",
                "pixel_sha256": "pb",
                "sha256": "b",
                "label": 1,
            },
        ]
        planned = msdd_baseline.split_captures(rows)
        self.assertEqual(
            planned[0]["evaluation_role"], planned[1]["evaluation_role"]
        )
        self.assertNotIn("excluded", planned[0]["evaluation_role"])
        self.assertEqual([row["label"] for row in planned], [0, 1])

    def test_pixel_duplicates_merge_different_capture_timestamps(self):
        rows = [
            {
                "record_id": "a",
                "capture_group": "capture-1",
                "pixel_sha256": "same",
                "sha256": "a",
                "label": 0,
            },
            {
                "record_id": "b",
                "capture_group": "capture-2",
                "pixel_sha256": "same",
                "sha256": "b",
                "label": 0,
            },
            {
                "record_id": "c",
                "capture_group": "capture-2",
                "pixel_sha256": "new",
                "sha256": "c",
                "label": 1,
            },
        ]
        planned = msdd_baseline.split_captures(rows)
        self.assertEqual(len({row["image_family"] for row in planned}), 1)
        self.assertEqual(
            sum(
                row["evaluation_role"] == "excluded_exact_duplicate"
                for row in planned
            ),
            1,
        )
        self.assertEqual(
            planned, msdd_baseline.split_captures(list(reversed(rows)))
        )

    def test_conflicting_labels_on_identical_pixels_are_excluded(self):
        rows = [
            {
                "record_id": "a",
                "capture_group": "capture-1",
                "pixel_sha256": "same",
                "sha256": "a",
                "label": 0,
            },
            {
                "record_id": "b",
                "capture_group": "capture-2",
                "pixel_sha256": "same",
                "sha256": "b",
                "label": 1,
            },
        ]
        planned = msdd_baseline.split_captures(rows)
        self.assertEqual(
            {row["evaluation_role"] for row in planned},
            {"excluded_conflicting_pixel_labels"},
        )

    def test_invalid_publisher_box_keeps_raw_numbers_and_image_label(self):
        xml = """<annotation><filename>sample.jpg</filename><size>
        <width>640</width><height>640</height></size><object>
        <name>inclusion</name><bndbox><xmin>167</xmin><ymin>516</ymin>
        <xmax>222</xmax><ymax>222</ymax></bndbox></object></annotation>"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.xml"
            path.write_text(xml)
            parsed = msdd.parse_annotation(path)
        self.assertEqual(parsed["image_label"], 1)
        box = parsed["objects"][0]
        self.assertEqual(box["raw_bbox_xyxy"], [167, 516, 222, 222])
        self.assertFalse(box["extent_within_declared_image"])
        self.assertFalse(box["localization_eligible"])

    def test_empty_author_annotation_stays_a_normal_image_label(self):
        xml = """<annotation><filename>normal.jpg</filename><size>
        <width>600</width><height>600</height></size></annotation>"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normal.xml"
            path.write_text(xml)
            parsed = msdd.parse_annotation(path)
        self.assertEqual(parsed["image_label"], 0)
        self.assertEqual(parsed["classes"], [])

    def test_xml_rejects_nonlocal_names_and_entity_declarations(self):
        for xml in (
            '<!DOCTYPE annotation [<!ENTITY a "x">]><annotation/>',
            "<annotation><filename>../outside.jpg</filename></annotation>",
        ):
            with self.subTest(xml=xml), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "untrusted.xml"
                path.write_text(xml)
                with self.assertRaises(ValueError):
                    msdd.parse_annotation(path)

    def test_access_and_data_license_must_be_explicit_before_reuse(self):
        card = {
            "name": "Metal Surface Defect Dataset",
            "conditionsOfAccess": "PUBLIC",
            "license": "https://creativecommons.org/licenses/by/4.0/",
        }

        def html():
            return (
                '<script type="application/ld+json">'
                + json.dumps(card)
                + "</script>"
            )

        self.assertEqual(msdd.public_card(html()), card)
        card["conditionsOfAccess"] = "RESTRICTED"
        with self.assertRaisesRegex(ValueError, "public"):
            msdd.public_card(html())
        card["conditionsOfAccess"] = "PUBLIC"
        card["license"] = "unknown"
        with self.assertRaisesRegex(ValueError, "license"):
            msdd.public_card(html())

    def test_empty_7zip_link_fields_are_not_symlinks(self):
        listing = "Path = Annotations/a.xml\nSize = 12\nFolder = -\nSymbolic Link = \nHard Link = \nCRC = AB00\n"
        rows = msdd.parse_listing(listing)
        self.assertEqual(rows[0]["member"], "Annotations/a.xml")
        self.assertEqual(rows[0]["bytes"], 12)

    def test_real_archive_links_and_traversal_are_rejected(self):
        for listing in (
            "Path = a\nSize = 12\nSymbolic Link = /etc/passwd\n",
            "Path = ../a\nSize = 12\n",
            "Path = C:\\escape\nSize = 12\n",
        ):
            with self.subTest(listing=listing), self.assertRaises(ValueError):
                msdd.parse_listing(listing)

    def test_published_archive_requires_both_ranges_and_publisher_digest(self):
        raw = b"abcdefghijk"
        requests = []

        def serve(request, timeout):
            bounds = re.fullmatch(
                r"bytes=(\d+)-(\d+)", request.headers["Range"]
            )
            start, last = map(int, bounds.groups())
            requests.append((start, last))
            return Response(raw[start : last + 1], start, last, len(raw))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "downloads").mkdir()
            (root / "downloads/msdd.rar.part").write_bytes(raw[:3])
            with (
                patch.object(msdd, "EXPECTED_BYTES", len(raw)),
                patch.object(
                    msdd, "EXPECTED_MD5", hashlib.md5(raw).hexdigest()
                ),
                patch.object(msdd.urllib.request, "urlopen", serve),
            ):
                receipt = msdd.download_in_ranges(
                    root, "https://publisher/archive"
                )
            self.assertEqual((root / "downloads/msdd.rar").read_bytes(), raw)
            self.assertEqual(receipt["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(sorted(requests), [(3, 6), (7, 10)])
            self.assertFalse((root / "downloads/msdd.rar.part").exists())

    def test_interruption_resumes_original_ranges_without_automatic_retry(self):
        raw = b"abcdefghijk"
        requests = []
        interrupted = False

        def serve(request, timeout):
            nonlocal interrupted
            bounds = re.fullmatch(
                r"bytes=(\d+)-(\d+)", request.headers["Range"]
            )
            start, last = map(int, bounds.groups())
            requests.append((start, last))
            fail = start == 3 and not interrupted
            if fail:
                interrupted = True
            return Response(raw[start : last + 1], start, last, len(raw), fail)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "downloads").mkdir()
            (root / "downloads/msdd.rar.part").write_bytes(raw[:3])
            with (
                patch.object(msdd, "EXPECTED_BYTES", len(raw)),
                patch.object(
                    msdd, "EXPECTED_MD5", hashlib.md5(raw).hexdigest()
                ),
                patch.object(msdd.urllib.request, "urlopen", serve),
            ):
                with self.assertRaises(ConnectionError):
                    msdd.download_in_ranges(root, "https://publisher/archive")
                self.assertFalse((root / "downloads/msdd.rar").exists())
                original = data.read_json(root / "msdd_range_request.json")
                msdd.download_in_ranges(root, "https://publisher/archive")
                self.assertEqual(
                    data.read_json(root / "msdd_range_request.json"), original
                )
            self.assertEqual((root / "downloads/msdd.rar").read_bytes(), raw)
            self.assertEqual(len(requests), 3)
            self.assertIn((4, 6), requests)

    def test_wrong_publisher_digest_cannot_publish_assembled_data(self):
        raw = b"abcdef"

        def serve(request, timeout):
            bounds = re.fullmatch(
                r"bytes=(\d+)-(\d+)", request.headers["Range"]
            )
            start, last = map(int, bounds.groups())
            return Response(raw[start : last + 1], start, last, len(raw))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(msdd, "EXPECTED_BYTES", len(raw)),
                patch.object(msdd, "EXPECTED_MD5", "0" * 32),
                patch.object(msdd.urllib.request, "urlopen", serve),
                self.assertRaisesRegex(ValueError, "publisher byte identity"),
            ):
                msdd.download_in_ranges(root, "https://publisher/archive")
            self.assertFalse((root / "downloads/msdd.rar").exists())


if __name__ == "__main__":
    unittest.main()
