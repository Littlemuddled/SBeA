"""只用HTTP Range读取远端ZIP中央目录并生成完整成员清单。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from remotezip import RemoteZip

from sbea_linux.data_tools.extract_zip import atomic_json, build_inventory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
    with RemoteZip(args.url, headers=headers) as archive:
        infos = archive.infolist()
    inventory = build_inventory(infos)
    inventory.update({"success": True, "remote_url": args.url, "range_only": True})
    atomic_json(args.output_json, inventory)
    print(
        json.dumps(
            {
                key: inventory[key]
                for key in (
                    "success",
                    "member_count",
                    "file_count",
                    "uncompressed_bytes",
                    "compression_methods",
                    "top_level_counts",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
