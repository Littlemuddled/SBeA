#!/usr/bin/env python3
"""用已验收的人工manifest重新组装既有ReID伪标签裁剪。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.data_tools.reid_pseudolabel import (  # noqa: E402
    assemble_reid_pseudolabel_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pseudolabel-root", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mapping-reference-npz", type=Path)
    args = parser.parse_args()
    result = assemble_reid_pseudolabel_manifest(
        pseudolabel_root=args.pseudolabel_root,
        base_manifest=args.base_manifest,
        output_root=args.output_dir,
        mapping_reference_npz=args.mapping_reference_npz,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
