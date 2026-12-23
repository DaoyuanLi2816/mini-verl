from __future__ import annotations

import getpass
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = REPO_ROOT / "benchmarks" / "multigpu-single-gpu-v1"


def _load(name: str) -> dict[str, object]:
    return json.loads((SUITE_DIR / name).read_text(encoding="utf-8"))


def test_multigpu_single_gpu_records_are_valid_and_pii_free() -> None:
    expected = {
        "t4.json": ("Tesla T4", "7.5", False, "float16", 4, 4),
        "l4.json": ("NVIDIA L4", "8.9", True, "bfloat16", 5, 5),
        "a100.json": ("NVIDIA A100-SXM4-80GB", "8.0", True, "bfloat16", 4, 6),
    }
    forbidden = (
        getpass.getuser().lower(),
        str(Path.home()).lower().replace("\\", "/"),
        "onedrive",
        "c:/users/",
        "/home/",
    )

    for filename, (gpu_name, cap, native_bf16, dtype, passed, total) in expected.items():
        path = SUITE_DIR / filename
        assert path.is_file(), f"missing archived multi-GPU record: {filename}"
        raw = path.read_text(encoding="utf-8")
        assert "\r\n" not in raw, f"{filename} must use LF line endings"
        lowered = raw.lower().replace("\\\\", "/").replace("\\", "/")
        for needle in forbidden:
            assert needle not in lowered, f"{filename} leaks {needle!r}"

        doc = _load(filename)
        assert doc["kind"] == "miniverl_multigpu_single_gpu_suite"
        assert doc["schema_version"] == 1
        env = doc["environment"]
        assert isinstance(env, dict)
        assert env["gpu_name"] == gpu_name
        assert env["gpu_capability"] == cap
        assert env["native_bf16_supported"] is native_bf16

        cases = doc["cases"]
        assert isinstance(cases, list)
        assert doc["cases_total"] == total
        assert doc["cases_passed"] == passed
        assert len(cases) == total
        assert sum(1 for c in cases if c.get("status") == "passed") == passed

        for case in cases:
            if "resolved_actor_dtype" in case:
                assert case["resolved_actor_dtype"] == dtype
            if "resolved_student_dtype" in case:
                assert case["resolved_student_dtype"] == dtype


def test_a100_diagnostic_findings_are_preserved_transparently() -> None:
    doc = _load("a100.json")
    cases = {case["case_id"]: case for case in doc["cases"]}  # type: ignore[index]

    assert cases["hydra_grpo_qwen2.5_7b_bf16"]["status"] == "passed"
    assert cases["hydra_grpo_qwen2.5_7b_bf16"]["exact_tensor_resume"] is True
    assert cases["hydra_ppo_qwen2.5_7b_bf16"]["status"] == "passed"
    assert cases["hydra_ppo_qwen2.5_7b_bf16"]["exact_tensor_resume"] is True

    # Non-bitwise Ampere sm_80 NF4+BF16 OPD replay is recorded honestly rather than hidden.
    opd_nf4 = cases["opd_qwen3_0.6b_1.7b_nf4"]
    assert opd_nf4["status"] == "failed"
    assert opd_nf4["oom_retries"] == 0
    assert opd_nf4["exact_tensor_resume"] is False

    # Qwen2.5-3B vs Qwen2.5-7B LM-head dimension mismatch (151936 vs 152064) fails closed.
    opd_3b_7b = cases["opd_qwen2.5_3b_7b_bf16"]
    assert opd_3b_7b["status"] == "failed"
    assert "151936 vs 152064" in str(opd_3b_7b["error"])
