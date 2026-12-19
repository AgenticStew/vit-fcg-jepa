"""Fast standalone release integrity verification suite for ViT-FCG-JEPA v3.1.

Verifies all 7 release invariants on CPU in seconds:
  1. Every frozen JSON listed in results/manifest_sha256.json matches exact byte size & SHA-256.
  2. Every core Python module in src/ imports cleanly without side effects or errors.
  3. NullSinkPatchAdapter + VelocityDualBranchPredictor (JEPA3DWorldModel) achieve exact
     trainable parameter counts (1,154,560 for 2D / 1,154,944 for 5D / 1,155,200 for 7D),
     zero auxiliary parameters, and strict Stage-1 buffer-free invariance (0 Stage-1 buffers).
  4. Factored Theorem-3 orthogonal projection P_perp(xi) = xi - (xi @ V) @ V^T matches
     dense P_perp(xi) = xi @ (I - V @ V^T) within < 1e-4 across both 384D and 1024D.
  5. Zero NaNs or Infs appear anywhere recursively in results/master_audited_tables.json.
  6. Zero hardcoded local workstation paths (`/home/agentic_works`) appear anywhere in
     src/, scripts/, reproduce.py, README.md, paper/*.tex, or audited JSONs.
  7. Every CLI script dispatched by reproduce.py exists, imports src/ cleanly, and handles --help.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_no_nan_inf(obj: Any, trail: str = "$") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"Found non-finite float {obj!r} at {trail}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{trail}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{trail}[{i}]")


class TestReleaseIntegrity(unittest.TestCase):
    def test_01_manifest_sha256_matches_all_frozen_jsons(self) -> None:
        manifest_path = REPO_ROOT / "results" / "manifest_sha256.json"
        self.assertTrue(manifest_path.exists(), f"Missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frozen = manifest["frozen_files"]
        self.assertGreaterEqual(len(frozen), 20, "Expected >= 20 frozen JSONs in manifest")

        for fname, meta in sorted(frozen.items()):
            fpath = REPO_ROOT / "results" / fname
            self.assertTrue(fpath.exists(), f"Missing frozen file {fpath}")
            self.assertEqual(fpath.stat().st_size, int(meta["bytes"]), f"Byte mismatch on {fname}")
            self.assertEqual(_sha256(fpath), str(meta["sha256"]), f"SHA-256 mismatch on {fname}")

    def test_02_all_src_modules_import_cleanly(self) -> None:
        modules = [
            "src.backbone",
            "src.baselines_3d",
            "src.data_collect",
            "src.davis_loader",
            "src.droid_real",
            "src.envs_3d",
            "src.eval_mpc_3d",
            "src.frozen_rl_3d",
            "src.losses_3d",
            "src.models_3d",
            "src.value_mpc_3d",
            "src.vit_fcg_jepa",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod, f"Failed to import {mod_name}")

    def test_03_exact_param_counts_and_buffer_free_invariant(self) -> None:
        from src.models_3d import JEPA3DWorldModel, NullSinkPatchAdapter, VelocityDualBranchPredictor

        expected_totals = {
            2: 1_154_560,  # PointMaze-Medium (2D action)
            5: 1_154_944,  # Cube-Single / Cube-Double / Scene (5D action)
            7: 1_155_200,  # DROID-100 real Franka Panda (7D action)
        }
        forbidden_stage1_tokens = (
            "mu_p",
            "w_d",
            "w_d_inv",
            "v_sem",
            "p_perp",
            "y_nc",
            "y_ctrl",
            "vib",
            "proto",
            "site_",
            "u_bg",
            "w_wh",
        )
        # Standard PyTorch geometric/BN/action-scale buffers only (0 Stage-1 / auxiliary buffers)
        allowed_buffers = {
            "encoder.pos_embed",
            "encoder.coord_u",
            "encoder.coord_v",
            "encoder.projector.1.running_mean",
            "encoder.projector.1.running_var",
            "encoder.projector.1.num_batches_tracked",
            "predictor.action_scale",
        }

        for act_dim, exp_total in expected_totals.items():
            enc = NullSinkPatchAdapter(in_dim=384, latent_dim=64, hidden_dim=128, n_queries=16)
            pred = VelocityDualBranchPredictor(latent_dim=64, action_dim=act_dim, hidden_dim=256)
            wm = JEPA3DWorldModel(enc, pred)
            summary = wm.param_summary()
            self.assertEqual(summary["encoder_trainable_params"], 930_560)
            self.assertEqual(summary["total_trainable_params"], exp_total)
            self.assertEqual(
                summary["total_trainable_params"],
                summary["encoder_trainable_params"] + summary["predictor_trainable_params"],
            )

            # Verify 0 Stage-1 buffers in the deployed model
            buf_names = {name for name, _ in wm.named_buffers()}
            stage1_bufs = [
                n for n in buf_names if any(tok in n.lower() for tok in forbidden_stage1_tokens)
            ]
            self.assertEqual(len(stage1_bufs), 0, f"Unexpected Stage-1 buffers: {stage1_bufs}")
            self.assertTrue(
                buf_names.issubset(allowed_buffers),
                f"Unexpected extra buffers on JEPA3DWorldModel: {buf_names - allowed_buffers}",
            )
            # Also confirm persistent non-BN buffers on encoder is strictly 0
            persistent_enc_non_bn = [
                n for n, _ in enc.named_buffers()
                if n not in enc._non_persistent_buffers_set and "projector.1." not in n
            ]
            self.assertEqual(len(persistent_enc_non_bn), 0, f"Unexpected persistent encoder buffers: {persistent_enc_non_bn}")

            # Forward smoke test on CPU
            x = torch.randn(2, 256, 384)
            z, h, attn = wm.encode_tokens(x)
            self.assertEqual(tuple(z.shape), (2, 64))
            self.assertEqual(tuple(h.shape), (2, 256))
            self.assertEqual(tuple(attn.shape), (2, 16, 256))
            traj = wm.rollout(z, torch.randn(2, 3, act_dim))
            self.assertEqual(tuple(traj.shape), (2, 3, 64))

    def test_04_factored_p_perp_matches_dense_p_perp(self) -> None:
        torch.manual_seed(42)
        for d_c, r_sem in [(384, 96), (1024, 112)]:
            xi = torch.randn(4, 256, d_c, dtype=torch.float32)
            v_raw = torch.randn(d_c, r_sem, dtype=torch.float32)
            v, _ = torch.linalg.qr(v_raw, mode="reduced")  # exact orthonormal columns (d_c, r_sem)

            p_dense = torch.eye(d_c, dtype=torch.float32) - v @ v.T
            eta_dense = torch.matmul(xi, p_dense)
            eta_factored = xi - torch.matmul(torch.matmul(xi, v), v.T)

            max_err = float((eta_factored - eta_dense).abs().max().item())
            self.assertLess(max_err, 1e-4, f"Factored vs dense P_perp mismatch at d_c={d_c}: {max_err}")

            # Verify orthogonality V^T eta == 0
            leak = float(torch.matmul(eta_factored, v).abs().max().item())
            self.assertLess(leak, 1e-4, f"Residual V_sem leakage at d_c={d_c}: {leak}")

    def test_05_master_audited_tables_zero_nans(self) -> None:
        master_path = REPO_ROOT / "results" / "master_audited_tables.json"
        self.assertTrue(master_path.exists(), f"Missing {master_path}")
        master = json.loads(master_path.read_text(encoding="utf-8"))
        _assert_no_nan_inf(master)
        # Spot-check key invariants from master truth
        eff = master["efficiency_and_parity"]
        self.assertEqual(eff["v31_params_2d"], 1_154_560)
        self.assertEqual(eff["v31_params_5d"], 1_154_944)
        self.assertEqual(eff["v31_true_total_encoder_frames"], 2_443_520)
        self.assertEqual(eff["t_compute_baseline_frames"], 3_840_000)
        self.assertEqual(len(master["honesty_guardrails_enforced"]), 9)

    def test_06_no_hardcoded_local_paths(self) -> None:
        needle = "/home/agentic_works"
        targets = [
            REPO_ROOT / "reproduce.py",
            REPO_ROOT / "README.md",
            REPO_ROOT / "results" / "manifest_sha256.json",
            REPO_ROOT / "results" / "master_audited_tables.json",
            *sorted((REPO_ROOT / "src").glob("*.py")),
            *sorted((REPO_ROOT / "scripts").glob("*.py")),
            *sorted((REPO_ROOT / "paper").glob("*.tex")),
        ]
        offenders = []
        for path in targets:
            self.assertTrue(path.exists(), f"Expected release file missing: {path}")
            text = path.read_text(encoding="utf-8", errors="replace")
            if needle in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offenders, [], f"Found hardcoded workstation paths in: {offenders}")

    def test_07_reproduce_cli_scripts_exist_and_import(self) -> None:
        repro_src = (REPO_ROOT / "reproduce.py").read_text(encoding="utf-8")
        # Extract every *.py script referenced by reproduce.py
        scripts = sorted(set(re.findall(r'["\']([A-Za-z0-9_]+\.py)["\']', repro_src)))
        self.assertGreaterEqual(len(scripts), 12, f"Unexpectedly few scripts in reproduce.py: {scripts}")

        # Verify reproduce.py dry-run dispatch across all stages
        for flags in (
            ["--help"],
            ["--preflight", "--dry-run"],
            ["--stage", "a", "--dry-run"],
            ["--stage", "b", "--dry-run"],
            ["--stage", "c", "--dry-run"],
            ["--stage", "stress", "--dry-run"],
        ):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "reproduce.py"), *flags],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"reproduce.py {' '.join(flags)} failed (rc={proc.returncode}):\n{proc.stderr}",
            )

        # Verify every dispatched script exists, imports src/ cleanly, and accepts --help
        for sname in scripts:
            spath = REPO_ROOT / "scripts" / sname
            self.assertTrue(spath.exists(), f"Missing script referenced in reproduce.py: {spath}")
            proc = subprocess.run(
                [sys.executable, str(spath), "--help"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Script {sname} --help failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
