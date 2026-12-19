#!/usr/bin/env python3
"""1-command reproduction & verification CLI for ViT-FCG-JEPA v3.1.

Examples:
    # Instant CPU checks (zero GPU, zero downloads required):
    python reproduce.py --verify-checksums
    python reproduce.py --print-tables
    python reproduce.py --rebuild-tables

    # GPU experiment runners (require MuJoCo EGL + DAVIS-2017 / DROID-100 assets):
    python reproduce.py --preflight
    python reproduce.py --stage a        # Stage A: 5-seed DINOv2 DAVIS shootout (v3, v3.1, baselines)
    python reproduce.py --stage b        # Stage B: Official 19.85M DINO-WM & V-JEPA 2 ViT-L/16
    python reproduce.py --stage c        # Stage C: Real-world lerobot/droid_100 5-fold CV
    python reproduce.py --stage stress   # Stress tests: T1, T2, T3, T4, T5B, T6, T_COMPUTE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
SCRIPTS_DIR = REPO_ROOT / "scripts"
MANIFEST_PATH = RESULTS_DIR / "manifest_sha256.json"
TABLES_MD_PATH = RESULTS_DIR / "master_audited_tables.md"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> bool:
    """Verify every frozen result JSON listed in results/manifest_sha256.json."""
    if not MANIFEST_PATH.exists():
        print(f"[FAIL] Missing manifest: {MANIFEST_PATH}", file=sys.stderr)
        return False
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen = manifest.get("frozen_files", {})
    if not frozen:
        print("[FAIL] Empty frozen_files table in manifest_sha256.json", file=sys.stderr)
        return False

    ok = True
    verified = 0
    for fname, meta in sorted(frozen.items()):
        fpath = RESULTS_DIR / fname
        if not fpath.exists():
            print(f"[FAIL] Missing frozen result file: {fpath}", file=sys.stderr)
            ok = False
            continue
        actual_bytes = fpath.stat().st_size
        actual_sha = _sha256_file(fpath)
        exp_bytes = int(meta["bytes"])
        exp_sha = str(meta["sha256"])
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            print(
                f"[FAIL] Checksum mismatch for {fname}: "
                f"got ({actual_bytes}B, {actual_sha[:12]}...) vs "
                f"expected ({exp_bytes}B, {exp_sha[:12]}...)",
                file=sys.stderr,
            )
            ok = False
        else:
            verified += 1
    if ok:
        print(f"[PASS] All {verified}/{len(frozen)} frozen result JSONs match manifest_sha256.json bit-for-bit.")
    return ok


def print_tables() -> None:
    if not TABLES_MD_PATH.exists():
        raise FileNotFoundError(f"Missing {TABLES_MD_PATH}")
    print(TABLES_MD_PATH.read_text(encoding="utf-8"))


def _run_script(script_name: str, extra_args: List[str] | None = None, dry_run: bool = False) -> None:
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name)] + (extra_args or [])
    print(f"$ {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def run_stage(stage: str, dry_run: bool = False) -> None:
    stage_map = {
        "a": [
            ("run_phase5_final_5seed.py", ["--phase", "all"]),
            ("run_phase6_v3_5seed.py", ["--phase", "all"]),
            ("run_phase6_v31_5seed.py", ["--part", "davis"]),
        ],
        "b": [
            ("download_stage_bc_assets.py", ["vjepa2"]),
            ("run_phase7_stage_b.py", ["--phase", "all"]),
            ("run_phase9_t1_dinowm_fs5.py", []),
            ("run_phase9_t6_vjepa2_5seed.py", []),
        ],
        "c": [
            ("download_stage_bc_assets.py", ["droid"]),
            ("run_phase8_droid_real.py", []),
            ("run_phase6_v31_5seed.py", ["--part", "droid"]),
        ],
        "stress": [
            ("run_batch1_gates.py", []),
            ("run_phase9_t_compute.py", []),
            ("run_phase9_t1_dinowm_fs5.py", []),
            ("run_phase9_t2_ablations.py", []),
            ("run_phase9_t3_clean.py", []),
            ("run_phase9_t4_attn_ood.py", []),
            ("run_phase9_t5b_chunked_bc.py", []),
            ("run_phase9_t6_vjepa2_5seed.py", []),
        ],
    }
    for script, args in stage_map[stage]:
        _run_script(script, args, dry_run=dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ViT-FCG-JEPA v3.1 verification and reproduction dispatcher."
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="Verify exact SHA-256 checksums of all 25 frozen audited result JSONs.",
    )
    parser.add_argument(
        "--rebuild-tables",
        action="store_true",
        help="Programmatically rebuild master_audited_tables.{json,md} and master_latex_tables.tex from frozen JSONs (without overwriting manifest_sha256.json unless --update-manifest is passed).",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="When combined with --rebuild-tables, regenerate results/manifest_sha256.json.",
    )
    parser.add_argument(
        "--print-tables",
        action="store_true",
        help="Print results/master_audited_tables.md to stdout.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run the 4 pre-flight mathematical unit tests (requires GPU + datasets).",
    )
    parser.add_argument(
        "--stage",
        choices=["a", "b", "c", "stress"],
        default=None,
        help="Dispatch full GPU reproduction stage: a (5-seed DINOv2), b (Official DINO-WM & V-JEPA 2), c (DROID-100), stress (T1-T6 & T_COMPUTE).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands for --preflight / --stage without executing.",
    )
    args = parser.parse_args()

    if not any([args.verify_checksums, args.rebuild_tables, args.print_tables, args.preflight, args.stage]):
        parser.print_help()
        return

    if args.verify_checksums:
        if not verify_checksums():
            sys.exit(1)
    if args.rebuild_tables:
        rebuild_args = ["--tables-only"]
        if args.update_manifest:
            rebuild_args.append("--update-manifest")
        _run_script("build_master_audited_assets.py", rebuild_args, dry_run=args.dry_run)
    if args.print_tables:
        print_tables()
    if args.preflight:
        _run_script("run_preflight_math_tests.py", [], dry_run=args.dry_run)
    if args.stage:
        run_stage(args.stage, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
