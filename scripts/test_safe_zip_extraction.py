#!/usr/bin/env python3
"""测试安全ZIP解包的stored/deflate、CRC、resume和路径穿越门禁。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.extract_zip import main as extract_main


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sbea-extract-test-") as temporary:
        root = Path(temporary)
        archive = root / "safe.zip"
        with ZipFile(archive, "w") as output:
            output.writestr("stored/value.bin", b"stored-data" * 100, ZIP_STORED)
            output.writestr("deflated/value.txt", b"deflated-data\n" * 100, ZIP_DEFLATED)
        target = root / "output"
        manifest = root / "manifest.json"
        arguments = [
            "--archive", str(archive),
            "--output-dir", str(target),
            "--manifest", str(manifest),
            "--progress-members", "1",
        ]
        if extract_main(arguments) != 0:
            raise AssertionError("Initial safe extraction failed")
        first = json.loads(manifest.read_text(encoding="utf-8"))
        if first["extracted_file_count"] != 2 or first["resumed_file_count"] != 0:
            raise AssertionError("Initial extraction counts are wrong")
        if extract_main(arguments) != 0:
            raise AssertionError("Resume extraction failed")
        second = json.loads(manifest.read_text(encoding="utf-8"))
        if second["extracted_file_count"] != 0 or second["resumed_file_count"] != 2:
            raise AssertionError("Verified resume counts are wrong")

        unsafe = root / "unsafe.zip"
        with ZipFile(unsafe, "w") as output:
            output.writestr("../escape.txt", b"must-not-extract")
        rejected = False
        try:
            extract_main(
                [
                    "--archive", str(unsafe),
                    "--output-dir", str(root / "unsafe-output"),
                    "--manifest", str(root / "unsafe.json"),
                ]
            )
        except RuntimeError as error:
            rejected = "Unsafe ZIP member path" in str(error)
        if not rejected or (root / "escape.txt").exists():
            raise AssertionError("ZIP path traversal was not rejected before extraction")

    print(
        json.dumps(
            {
                "success": True,
                "stored_and_deflate_verified": True,
                "resume_crc_verified": True,
                "path_traversal_rejected": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
