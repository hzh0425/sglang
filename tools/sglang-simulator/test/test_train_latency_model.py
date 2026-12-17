"""Unit tests for training ML latency models (v1, v2 mixed-batch, and per-stage PP)."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import AcceleratorInfo, ModelInfo
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from sglang_simulator.time_predictor.ml import MLTimePredictor
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES_V2,
    STEP_FEATURE_NAMES,
)
from sglang_simulator.tools.collect_baseline.hooks import _batch_prefill_count
from sglang_simulator.tools.train_ml_time_predictor import train as trainer


def test_train_and_predict(tmp_path):
    example = Path(trainer.__file__).with_name("example_steps.jsonl")
    output = tmp_path / "models"
    trainer.main(["--data-root", str(example), "--out-dir", str(output)])

    summary = json.loads((output / "summary.json").read_text())
    assert summary["train_rows"] > 0 and summary["test_rows"] > 0
    assert summary["train_rows"] + summary["test_rows"] == summary["final_fit_rows"]
    assert summary["feature_schema"] == "v1"
    assert set(summary["metrics"]) == {"l2", "p50"}

    batch = ScheduleBatch(
        [
            ScheduleRequest(extend_length=4, past_kv_length=12),
            ScheduleRequest(extend_length=8, past_kv_length=0),
        ]
    )
    for loss in ("l2", "p50"):
        model = output / f"latency_model_hgbmono_{loss}.pkl"
        predictor = MLTimePredictor(None, None, None, str(model))
        latency = predictor.predict_infer_time(batch)
        assert math.isfinite(latency) and latency > 0

        scaled = MLTimePredictor(
            None, None, None, str(model), prefill_scale_factor=2, decode_scale_factor=3
        )
        verify = ScheduleBatch([ScheduleRequest(4, 12)], prefill=False)
        cached_prefill = ScheduleBatch([ScheduleRequest(1, 12)], prefill=True)
        for step, factor in ((verify, 3), (cached_prefill, 2)):
            assert scaled.predict_infer_time(
                step
            ) == factor * predictor.predict_infer_time(step)


def _write_stage_steps(path: Path, *, pp_rank: int, pp_size: int, base_s: float):
    rows = []
    # Mix of pure EXTEND (including 1-token tail), DECODE, and MIXED batches.
    for i in range(6):
        ext = 1 if i == 0 else 64 * (i + 1)
        past = 512 if i == 0 else 128 * i
        rows.append(
            {
                "forward_mode": 1,
                "prefill_count": 1,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"e{i}",
                        "extend_input_len": ext,
                        "prefix_indices_len": past,
                    }
                ],
                "iter_latency": base_s + 0.002 * (i + 1),
            }
        )
    for i in range(6):
        rows.append(
            {
                "forward_mode": 2,
                "prefill_count": 0,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"d{i}_0",
                        "extend_input_len": 1,
                        "prefix_indices_len": 256 * (i + 1),
                    },
                    {
                        "rid": f"d{i}_1",
                        "extend_input_len": 1,
                        "prefix_indices_len": 128 * (i + 1),
                    },
                ],
                "iter_latency": base_s * 0.4 + 0.0005 * (i + 1),
            }
        )
    for i in range(4):
        rows.append(
            {
                "forward_mode": 3,
                "prefill_count": 1,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"m{i}_p",
                        "extend_input_len": 1,
                        "prefix_indices_len": 1024,
                    },
                    {
                        "rid": f"m{i}_d",
                        "extend_input_len": 1,
                        "prefix_indices_len": 512,
                    },
                ],
                "iter_latency": base_s * 0.8 + 0.001 * (i + 1),
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_train_v2_and_per_stage_pp_bundles(tmp_path):
    collect_dir = tmp_path / "baseline_pp2"
    collect_dir.mkdir()
    _write_stage_steps(
        collect_dir / "TP0-PP0.schedule_batch.jsonl",
        pp_rank=0,
        pp_size=2,
        base_s=0.020,
    )
    _write_stage_steps(
        collect_dir / "TP0-PP1.schedule_batch.jsonl",
        pp_rank=1,
        pp_size=2,
        base_s=0.060,
    )

    # Omitting --pp-rank on a multi-stage directory fails fast instead of mixing stages.
    with pytest.raises(ValueError, match="Multiple pipeline stages detected"):
        trainer.main(
            [
                "--data-root",
                str(collect_dir),
                "--forward-modes",
                "1",
                "2",
                "3",
                "--feature-schema",
                "v2",
                "--loss",
                "l2",
                "--out-dir",
                str(tmp_path / "mixed_fail"),
            ]
        )

    stage_models = []
    for rank in (0, 1):
        out_dir = tmp_path / f"pp{rank}_model"
        trainer.main(
            [
                "--data-root",
                str(collect_dir),
                "--pp-rank",
                str(rank),
                "--forward-modes",
                "1",
                "2",
                "3",
                "--feature-schema",
                "v2",
                "--fit",
                "phase-log",
                "--loss",
                "l2",
                "--out-dir",
                str(out_dir),
            ]
        )
        summary = json.loads((out_dir / "summary.json").read_text())
        assert summary["feature_schema"] == "v2"
        assert summary["pp_rank"] == rank
        assert summary["final_fit_rows"] == 16
        model_path = out_dir / "latency_model_hgbmono_l2.pkl"
        stage_models.append(str(model_path))

    # Load both v2 stage bundles into MLTimePredictor and verify distinct stage estimates.
    import joblib

    assert joblib.load(stage_models[0])["features"] == list(ML_FEATURE_NAMES_V2)
    pred = MLTimePredictor(
        ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=4096),
        AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        ),
        SchedulerConfig(server_info=SimpleNamespace(pp_size=2)),
        stage_database_paths=stage_models,
        pp_comm_ms=3.0,
    )
    extend_one = ScheduleBatch([ScheduleRequest(1, 512)], prefill=True, prefill_count=1)
    decode_batch = ScheduleBatch(
        [ScheduleRequest(1, 512), ScheduleRequest(1, 256)],
        prefill=False,
        prefill_count=0,
    )
    mixed_batch = ScheduleBatch(
        [ScheduleRequest(1, 1024), ScheduleRequest(1, 512)],
        prefill=True,
        prefill_count=1,
    )
    for batch in (extend_one, decode_batch, mixed_batch):
        s0 = pred.predict_stage_time(batch, pp_rank=0, pp_size=2)
        s1 = pred.predict_stage_time(batch, pp_rank=1, pp_size=2)
        assert math.isfinite(s0) and math.isfinite(s1)
        assert s1 > s0 > 0


def test_collect_baseline_batch_prefill_count():
    ext_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: False,
            is_extend_without_speculative=lambda: True,
        ),
        decoding_reqs=None,
    )
    assert _batch_prefill_count(ext_batch, 3) == 3

    dec_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: False,
            is_extend_without_speculative=lambda: False,
        ),
        decoding_reqs=None,
    )
    assert _batch_prefill_count(dec_batch, 4) == 0

    mixed_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: True,
            is_extend_without_speculative=lambda: False,
        ),
        mix_running_indices_cpu=[1, 2],
    )
    assert _batch_prefill_count(mixed_batch, 3) == 1


def test_pp_rank_filter_excludes_untagged_files_and_rows(tmp_path):
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    untagged_row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "request_infos": [
            {"rid": "u0", "extend_input_len": 128, "prefix_indices_len": 0}
        ],
        "iter_latency": 0.100,
    }
    pp1_row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "pp_rank": 1,
        "pp_size": 2,
        "request_infos": [
            {"rid": "p0", "extend_input_len": 128, "prefix_indices_len": 0}
        ],
        "iter_latency": 0.010,
    }
    (mixed_dir / "TP0.schedule_batch.jsonl").write_text(
        json.dumps(untagged_row) + "\n", encoding="utf-8"
    )
    (mixed_dir / "TP0-PP1.schedule_batch.jsonl").write_text(
        json.dumps(pp1_row) + "\n", encoding="utf-8"
    )

    rows, skipped = trainer.load_rows(
        [str(mixed_dir)], [1], 30.0, feature_schema="v2", pp_rank=1
    )
    assert [r[2] for r in rows] == pytest.approx([0.010])
    assert skipped.get("pp_rank") == 1

    # Pure legacy (untagged) directory with --pp-rank must reject rather than load untagged rows.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "TP0.schedule_batch.jsonl").write_text(
        json.dumps(untagged_row) + "\n", encoding="utf-8"
    )
    rows_none, skipped_none = trainer.load_rows(
        [str(legacy_dir)], [1], 30.0, feature_schema="v2", pp_rank=1
    )
    assert rows_none == []
    assert skipped_none.get("pp_rank") == 1
    with pytest.raises(ValueError, match="no usable training rows"):
        trainer.main(
            [
                "--data-root",
                str(legacy_dir),
                "--pp-rank",
                "1",
                "--out-dir",
                str(tmp_path / "legacy_fail"),
            ]
        )

    # Without --pp-rank, legacy untagged directory continues to load normally.
    rows_legacy, _ = trainer.load_rows([str(legacy_dir)], [1], 30.0)
    assert [r[2] for r in rows_legacy] == pytest.approx([0.100])


class _PhaseConstReg:
    last_rows: list[list[float]] = []

    def __init__(self, val: float):
        self.val = val

    def predict(self, rows):
        _PhaseConstReg.last_rows = [list(r) for r in rows]
        return [self.val for _ in rows]


def test_v1_and_v2_align_single_token_extend_phase_between_train_and_inference(
    tmp_path,
):
    import joblib

    step_file = tmp_path / "TP0.schedule_batch.jsonl"
    row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "request_infos": [
            {"rid": "e1", "extend_input_len": 1, "prefix_indices_len": 1023}
        ],
        "iter_latency": 0.080,
    }
    step_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    batch = ScheduleBatch([ScheduleRequest(1, 1023)], prefill=True, prefill_count=1)

    for schema_name in ("v1", "v2"):
        rows, _ = trainer.load_rows(
            [str(step_file)], [1, 2], 30.0, feature_schema=schema_name
        )
        assert len(rows) == 1
        train_feats = rows[0][1]
        # Both v1 and v2 mark a 1-token EXTEND as prefill (is_decode=0, is_prefill=1).
        assert train_feats[16:18] == [0, 1]

        feature_names = trainer._resolve_feature_names(rows, schema_name)
        bundle = {
            "features": list(feature_names),
            "model": _PhaseConstReg(0.080),
            "decode_model": _PhaseConstReg(0.005),
        }
        bundle_path = tmp_path / f"phase_{schema_name}.pkl"
        joblib.dump(bundle, bundle_path)

        # Training-side phase-log predictor selects prefill model (0.080), not decode (0.005).
        train_pred = trainer.predict_bundle(bundle, trainer.as_arrays(rows)[0])
        assert train_pred[0] == pytest.approx(0.080)

        # Inference-side MLTimePredictor produces identical features and selects prefill model.
        ml_pred = MLTimePredictor(None, None, None, str(bundle_path))
        _PhaseConstReg.last_rows = []
        assert ml_pred.predict_infer_time(batch) == pytest.approx(0.080)
        assert _PhaseConstReg.last_rows == [train_feats]


def test_step_features_learn_dp_imbalance_while_preserving_v1_monotonicity(tmp_path):
    import joblib

    # Grouped attn_dp_size=2 traces where unbalanced (0, 4) incurs padding overhead
    # over balanced (4, 4) at equal KV length, while larger balanced (8, 8) is slower.
    dp_dir = tmp_path / "dp2_steps"
    dp_dir.mkdir()
    rank_rows = {0: [], 1: []}
    step_id = 0
    for bs0, bs1, lat_s in (
        (0, 4, 0.028),
        (4, 4, 0.025),
        (0, 8, 0.033),
        (8, 8, 0.030),
    ):
        for rep in range(12):
            past = 65536 + rep * 64
            for dp_rank, bs in ((0, bs0), (1, bs1)):
                rank_rows[dp_rank].append(
                    {
                        "step_id": step_id,
                        "attn_dp_size": 2,
                        "attn_dp_rank": dp_rank,
                        "forward_mode": 2,
                        "request_infos": [
                            {
                                "rid": f"s{step_id}_r{dp_rank}_{i}",
                                "extend_input_len": 4,
                                "prefix_indices_len": past,
                            }
                            for i in range(bs)
                        ],
                        "iter_latency": lat_s,
                    }
                )
            step_id += 1
    for dp_rank, items in rank_rows.items():
        (dp_dir / f"TP{dp_rank * 4}-ADP{dp_rank}.schedule_batch.jsonl").write_text(
            "\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8"
        )

    dp_out = tmp_path / "dp2_model"
    trainer.main(
        [
            "--data-root",
            str(dp_dir),
            "--forward-modes",
            "2",
            "--loss",
            "l2",
            "--out-dir",
            str(dp_out),
        ]
    )
    model_path = dp_out / "latency_model_hgbmono_l2.pkl"
    bundle = joblib.load(model_path)
    assert bundle["features"] == list(STEP_FEATURE_NAMES)
    assert "dp_bs_imbalance" in bundle["features"]
    assert "is_dp_unbalanced" in bundle["features"]

    pred = MLTimePredictor(None, None, None, str(model_path))
    empty = ScheduleBatch([], prefill=False)
    bs4 = ScheduleBatch([ScheduleRequest(4, 65536) for _ in range(4)], prefill=False)
    bs8 = ScheduleBatch([ScheduleRequest(4, 65536) for _ in range(8)], prefill=False)
    unbal_0_4 = pred.predict_step((empty, bs4))
    bal_4_4 = pred.predict_step((bs4, bs4))
    bal_8_8 = pred.predict_step((bs8, bs8))
    assert unbal_0_4 > bal_4_4 + 0.001
    assert bal_8_8 > bal_4_4

    # Single-rank v1 training keeps strict +1 monotonicity on batch_size/sum_extend.
    v1_file = tmp_path / "TP0.schedule_batch.jsonl"
    v1_rows = []
    for bs, lat_s in ((4, 0.030), (8, 0.020)):
        for rep in range(30):
            v1_rows.append(
                {
                    "forward_mode": 2,
                    "request_infos": [
                        {
                            "rid": f"v1_{bs}_{rep}_{i}",
                            "extend_input_len": 4,
                            "prefix_indices_len": 65536,
                        }
                        for i in range(bs)
                    ],
                    "iter_latency": lat_s,
                }
            )
    v1_file.write_text(
        "\n".join(json.dumps(r) for r in v1_rows) + "\n", encoding="utf-8"
    )
    v1_out = tmp_path / "v1_model"
    trainer.main(
        [
            "--data-root",
            str(v1_file),
            "--forward-modes",
            "2",
            "--loss",
            "l2",
            "--out-dir",
            str(v1_out),
        ]
    )
    v1_pred = MLTimePredictor(
        None, None, None, str(v1_out / "latency_model_hgbmono_l2.pkl")
    )
    assert v1_pred.predict_infer_time(bs8) >= v1_pred.predict_infer_time(bs4)


def test_linear_residual_extrapolates_beyond_train_kv(tmp_path):
    """linear-residual preserves in-domain fit and extrapolates KV latency OOD."""
    data_file = tmp_path / "TP0.schedule_batch.jsonl"
    rows = []
    # Synthetic decode steps capped at sum_past <= 1.0M tokens (4 ms / M_tok slope).
    for bs in (2, 4, 8, 12, 16):
        for kv_per_req in (10_000, 30_000, 50_000, 62_500):
            sum_past = bs * kv_per_req
            if sum_past > 1_000_000:
                continue
            lat_s = 0.010 + 0.002 * math.sqrt(bs) + 0.004 * (sum_past / 1e6)
            for rep in range(6):
                rows.append(
                    {
                        "forward_mode": 2,
                        "request_infos": [
                            {
                                "rid": f"r_{bs}_{kv_per_req}_{rep}_{i}",
                                "extend_input_len": 8,
                                "prefix_indices_len": kv_per_req,
                            }
                            for i in range(bs)
                        ],
                        "iter_latency": lat_s,
                    }
                )
    data_file.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "linres_model"
    trainer.main(
        [
            "--data-root",
            str(data_file),
            "--forward-modes",
            "2",
            "--fit",
            "linear-residual",
            "--loss",
            "p50",
            "--out-dir",
            str(out_dir),
        ]
    )
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["fit"] == "linear-residual"
    assert summary["metrics"]["p50"]["MAPE_pct"] < 5.0

    pred = MLTimePredictor(
        None, None, None, str(out_dir / "latency_model_hgbmono_p50.pkl")
    )

    def _batch(bs: int, total_kv: int) -> ScheduleBatch:
        per_req = total_kv // bs
        return ScheduleBatch(
            [ScheduleRequest(8, per_req) for _ in range(bs)], prefill=False
        )

    # In-domain accuracy at 1.0M KV.
    t_1m = pred.predict_infer_time(_batch(16, 1_000_000))
    expected_1m = 0.010 + 0.002 * math.sqrt(16) + 0.004 * 1.0
    assert abs(t_1m - expected_1m) / expected_1m < 0.05

    # OOD extrapolation at 2.0M and 3.0M KV (2x-3x training max): must grow linearly.
    t_2m = pred.predict_infer_time(_batch(16, 2_000_000))
    t_3m = pred.predict_infer_time(_batch(16, 3_000_000))
    assert t_2m > t_1m + 0.003
    assert t_3m > t_2m + 0.003
    expected_3m = 0.010 + 0.002 * math.sqrt(16) + 0.004 * 3.0
    assert abs(t_3m - expected_3m) / expected_3m < 0.05


def test_linear_residual_trend_enforces_nonnegative_slopes():
    import numpy as np
    from sglang_simulator.time_predictor.ml_features import (
        ML_FEATURE_NAMES,
        extract_ml_features_for_schema,
    )
    from sglang_simulator.tools.train_ml_time_predictor.train import train_bundle

    case = Path("synthetic_prefill")
    rows = []
    # >95% bs=1 large-extend rows (194/200) plus a few bs=4 smaller-extend rows
    # (6/200) reproduces the confounding where an unconstrained linear trend
    # learns a negative batch_size slope.
    for i in range(194):
        past = int(i * 500)
        feat = extract_ml_features_for_schema(
            [8192], [past], ML_FEATURE_NAMES, prefill=True, prefill_count=1
        )
        rows.append((case, feat, 0.30 + 1.5e-6 * past))
    for i in range(6):
        feat = extract_ml_features_for_schema(
            [512] * 4, [0] * 4, ML_FEATURE_NAMES, prefill=True, prefill_count=4
        )
        rows.append((case, feat, 0.20 + 0.001 * i))

    bundle = train_bundle(rows, "l2", 42, "linear-residual")
    model = bundle["model"]

    assert np.all(model.trend.coef_ >= 0.0)

    # Multi-request batch with the same total extend/past must not collapse
    # below bs=1.
    f_bs1 = np.asarray(
        [
            extract_ml_features_for_schema(
                [8192], [100_000], ML_FEATURE_NAMES, prefill=True, prefill_count=1
            )
        ]
    )
    f_bs4 = np.asarray(
        [
            extract_ml_features_for_schema(
                [2048] * 4,
                [25_000] * 4,
                ML_FEATURE_NAMES,
                prefill=True,
                prefill_count=4,
            )
        ]
    )
    assert model.predict(f_bs4)[0] >= model.predict(f_bs1)[0]

    # Past extrapolation above the 96.5K training ceiling remains strictly
    # positive and linear.
    extrap = []
    for past in (150_000, 250_000, 350_000):
        f = np.asarray(
            [
                extract_ml_features_for_schema(
                    [8192], [past], ML_FEATURE_NAMES, prefill=True, prefill_count=1
                )
            ]
        )
        extrap.append(float(model.predict(f)[0]))
    step1 = extrap[1] - extrap[0]
    step2 = extrap[2] - extrap[1]
    assert step1 > 0.0
    assert step2 == pytest.approx(step1, rel=1e-6)


def test_estimate_idle_prefill_cpu_cap_s():
    from sglang_simulator.tools.train_ml_time_predictor.train import (
        _estimate_idle_prefill_cpu_cap_s,
    )

    # Single-DP style IDLE->ACT records: gpu=350ms while host run_batch returns in 200ms.
    async_records = []
    t = 1000.0
    for _ in range(12):
        async_records.append(
            {
                "forward_mode": 2,
                "start_timestamp": t,
                "end_timestamp": t + 0.020,
                "gpu_stream_ms": 20.0,
            }
        )
        t += 0.250
        async_records.append(
            {
                "forward_mode": 1,
                "start_timestamp": t,
                "end_timestamp": t + 0.200,
                "gpu_stream_ms": 350.0,
            }
        )
        t += 0.400
    assert _estimate_idle_prefill_cpu_cap_s(async_records) == pytest.approx(
        0.200, abs=1e-6
    )

    # Synchronized DP/CP style IDLE->ACT records: gpu=200ms, host=195ms -> no cap.
    synced_records = []
    t = 2000.0
    for _ in range(12):
        synced_records.append(
            {
                "forward_mode": 2,
                "start_timestamp": t,
                "end_timestamp": t + 0.020,
                "gpu_stream_ms": 20.0,
            }
        )
        t += 0.250
        synced_records.append(
            {
                "forward_mode": 1,
                "start_timestamp": t,
                "end_timestamp": t + 0.195,
                "gpu_stream_ms": 200.0,
            }
        )
        t += 0.300
    assert _estimate_idle_prefill_cpu_cap_s(synced_records) is None
