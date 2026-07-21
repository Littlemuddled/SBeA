"""教程中命令入口、Shell语法和配置引用的可执行审计。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


SCRIPT_PATTERN = re.compile(r"scripts/[A-Za-z0-9_.-]+\.(?:py|sh)")
CONFIG_PATTERN = re.compile(r"configs/[A-Za-z0-9_./-]+\.ya?ml")
CONSOLE_PATTERN = re.compile(r"(?m)^\s*(sbea(?:-[a-z0-9-]+)?)\s+\\?\s*$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return {
        "command": command,
        "return_code": completed.returncode,
        "output": completed.stdout,
        "passed": completed.returncode == 0,
    }


def audit_documented_commands(
    *, repo: Path, documents: Iterable[Path], output_dir: Path
) -> dict[str, Any]:
    """实际导入Python入口并核对教程引用，不以文件存在代替可执行性。"""

    repo = repo.resolve()
    document_paths = [path.resolve() for path in documents]
    if not document_paths:
        raise ValueError("至少需要一份教程文档")
    missing_documents = [str(path) for path in document_paths if not path.is_file()]
    if missing_documents:
        raise FileNotFoundError(f"教程文档缺失: {missing_documents}")
    combined = "\n".join(path.read_text(encoding="utf-8") for path in document_paths)
    script_refs = sorted(set(SCRIPT_PATTERN.findall(combined)))
    config_refs = sorted(set(CONFIG_PATTERN.findall(combined)))
    console_refs = sorted(set(CONSOLE_PATTERN.findall(combined)))
    if not script_refs:
        raise RuntimeError("教程中没有提取到任何scripts命令")

    records = []
    for reference in script_refs:
        path = repo / reference
        if not path.is_file():
            records.append(
                {
                    "type": "script",
                    "reference": reference,
                    "command": None,
                    "return_code": None,
                    "output": "missing file",
                    "passed": False,
                }
            )
            continue
        command = (
            [sys.executable, str(path), "--help"]
            if path.suffix == ".py"
            else ["bash", "-n", str(path)]
        )
        records.append({"type": "script", "reference": reference, **_run(command, repo)})

    for reference in config_refs:
        path = repo / reference
        # `custom_dataset.yaml`、`custom_dataset.full.yaml`和sessions下配置由用户按教程
        # 从模板生成；发布仓库不应预先放入这些含私有绝对路径的文件。只有example和
        # official配置属于仓库内必须存在的引用。
        required_in_repo = ".example." in path.name or path.name.startswith("official_")
        exists = path.is_file() and path.stat().st_size > 0
        records.append(
            {
                "type": "config",
                "reference": reference,
                "command": None,
                "return_code": 0 if exists else None,
                "output": str(path) if exists else "user-generated configuration",
                "required_in_repo": required_in_repo,
                "passed": exists or not required_in_repo,
            }
        )

    for reference in console_refs:
        environment_entry = Path(sys.executable).resolve().parent / reference
        path_entry = shutil.which(reference)
        executable = (
            str(environment_entry)
            if environment_entry.is_file()
            else path_entry
        )
        if executable is None:
            records.append(
                {
                    "type": "console",
                    "reference": reference,
                    "command": None,
                    "return_code": None,
                    "output": "not installed in PATH",
                    "passed": False,
                }
            )
        else:
            records.append(
                {
                    "type": "console",
                    "reference": reference,
                    **_run([str(executable), "--help"], repo),
                }
            )

    failed = [record for record in records if not record["passed"]]
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "documented_command_help.log"
    log_lines = []
    for record in records:
        log_lines.append(
            f"[{record['type']}] {record['reference']} "
            f"return_code={record['return_code']} passed={record['passed']}"
        )
        if record["command"]:
            log_lines.append("command=" + " ".join(record["command"]))
        if record["output"]:
            log_lines.append(str(record["output"]).rstrip())
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    report = {
        "success": not failed,
        "repo": str(repo),
        "documents": [
            {"path": str(path), "sha256": _sha256(path)} for path in document_paths
        ],
        "script_reference_count": len(script_refs),
        "config_reference_count": len(config_refs),
        "console_reference_count": len(console_refs),
        "record_count": len(records),
        "failed_count": len(failed),
        "records": records,
        "output_files": [log_path.name, "documentation_command_audit.json"],
    }
    report_path = output_dir / "documentation_command_audit.json"
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    return report
