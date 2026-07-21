#!/usr/bin/env python3
"""VisTR可配置动物数、query重置和resume禁止变更的回归。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sbea_linux.training.vistr_instances import (
    QUERY_EMBEDDING_KEY,
    configure_instances_per_frame,
    load_task_weights_with_query_resize,
    validate_expected_instance_count,
)


class TinyVisTR(nn.Module):
    """只保留query和共享层，用于证明迁移允许集，不替代真实VisTR。"""

    def __init__(self, query_count: int) -> None:
        super().__init__()
        self.vistr = nn.Module()
        self.vistr.query_embed = nn.Embedding(query_count, 4)
        self.vistr.shared = nn.Linear(4, 4)


def main() -> int:
    args = SimpleNamespace(num_frames=9, num_queries=18, num_out=2)
    contract = configure_instances_per_frame(args, 3, allow_resize=True)
    if (args.num_queries, args.num_out) != (27, 3):
        raise AssertionError("VisTR query/matcher count did not follow instances-per-frame")
    try:
        configure_instances_per_frame(
            SimpleNamespace(num_frames=9, num_queries=18, num_out=2),
            3,
            allow_resize=False,
        )
    except RuntimeError as error:
        if "while resuming" not in str(error):
            raise
    else:
        raise AssertionError("VisTR resume accepted an instance-count architecture change")

    torch.manual_seed(7)
    source = TinyVisTR(18)
    target = TinyVisTR(27)
    source_state = source.state_dict()
    result = load_task_weights_with_query_resize(target, source_state)
    if result["missing_keys"] != [QUERY_EMBEDDING_KEY]:
        raise AssertionError(result)
    if not torch.equal(
        target.state_dict()["vistr.shared.weight"], source_state["vistr.shared.weight"]
    ):
        raise AssertionError("VisTR shared task weights were not transferred exactly")
    if tuple(target.vistr.query_embed.weight.shape) != (27, 4):
        raise AssertionError("VisTR target query embedding shape changed unexpectedly")

    same = TinyVisTR(18)
    same_result = load_task_weights_with_query_resize(same, source_state)
    if same_result["query_embedding_resized"] is not False:
        raise AssertionError("Same-size VisTR task checkpoint did not load strictly")
    validate_expected_instance_count(3, 3)
    try:
        validate_expected_instance_count(2, 3)
    except RuntimeError as error:
        if "configured animal_count=3" not in str(error):
            raise
    else:
        raise AssertionError("VisTR inference accepted checkpoint/config animal mismatch")

    print(
        json.dumps(
            {
                "success": True,
                "source_instances": 2,
                "target_instances": contract["target_instances_per_frame"],
                "target_queries": contract["num_queries"],
                "only_query_embedding_reset": True,
                "resume_resize_rejected": True,
                "inference_mismatch_rejected": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
