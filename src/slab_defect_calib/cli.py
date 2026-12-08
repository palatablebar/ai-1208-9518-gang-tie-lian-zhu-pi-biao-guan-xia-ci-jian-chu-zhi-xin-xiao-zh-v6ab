"""Command-line entry point providing demo, bench, fuzz, and serve subcommands."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Sequence

from slab_defect_calib.coordinator import SlabCalibrationPipeline
from slab_defect_calib.http_api import create_http_server
from slab_defect_calib.order_free_moments.service import OrderFreeMomentEngine
from slab_defect_calib.score_logit_calibrator.service import stable_sigmoid, stable_softmax
from slab_defect_calib.slab_policy_ledger.contracts import LabFeedbackRecord, PolicyPublishRequest

CAMERAS = ("TOP_WIDE", "BOTTOM_WIDE", "NARROW_LEFT", "NARROW_RIGHT", "CORNER_OBLIQUE")
GRADES = ("Q355B", "IF_AUTO", "SILICON_30W")


def default_data_dir() -> str:
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return env_dir
    return os.path.join(tempfile.gettempdir(), "slab_defect_calib")


def _generate_synthetic_slabs(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    base_ts = 1765000000.0
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        if idx % 17 == 0:
            grade = "SILICON_30W"
        elif idx % 3 == 0:
            grade = "IF_AUTO"
        else:
            grade = "Q355B"
        cam = CAMERAS[idx % len(CAMERAS)]
        is_crack = rng.random() < (0.24 if cam == "CORNER_OBLIQUE" else 0.14)
        logit = rng.gauss(2.2, 0.85) if is_crack else rng.gauss(-2.1, 0.90)
        defect_cls = "longitudinal_crack" if is_crack else "clean"
        cast_ts = base_ts + idx * 12.0 + rng.uniform(-5.0, 5.0)
        ingest_ts = cast_ts + rng.uniform(0.5, 18.0)

        use_um = (idx % 4 == 0)
        use_kelvin = (idx % 5 == 0)
        use_klux = (idx % 6 == 0)
        depth_mm = max(0.05, rng.gauss(2.8 if is_crack else 0.35, 0.25))
        length_mm = max(1.0, rng.gauss(145.0 if is_crack else 14.0, 12.0))
        temp_c = rng.gauss(965.0, 18.0)
        scale_um = max(5.0, rng.gauss(48.0, 8.0))
        illum_lux = max(500.0, rng.gauss(14500.0, 900.0))

        features: dict[str, Any] = {
            "crack_depth_mm": depth_mm * 1000.0 if use_um else depth_mm,
            "crack_length_mm": length_mm,
            "slab_temp_c": temp_c + 273.15 if use_kelvin else temp_c,
            "scale_thickness_um": scale_um,
            "illumination_lux": illum_lux / 1000.0 if use_klux else illum_lux,
        }
        units: dict[str, str] = {
            "crack_depth_mm": "um" if use_um else "mm",
            "crack_length_mm": "mm",
            "slab_temp_c": "K" if use_kelvin else "C",
            "scale_thickness_um": "um",
            "illumination_lux": "klux" if use_klux else "lux",
        }
        rows.append(
            {
                "slab_id": f"SLAB-{seed}-{idx:05d}",
                "heat_id": f"HEAT-{100 + (idx // 12)}",
                "grade_code": grade,
                "camera_id": cam,
                "cast_ts": cast_ts,
                "ingest_ts": ingest_ts,
                "raw_logit": logit,
                "features": features,
                "feature_units": units,
                "defect_class": defect_cls,
            }
        )
    return rows


def run_demo(data_dir: str) -> dict[str, Any]:
    run_root = Path(data_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    pipeline = SlabCalibrationPipeline(data_dir=run_root / f"demo_{int(time.time() * 1000)}")

    records = _generate_synthetic_slabs(count=24, seed=7)
    records.append(
        {
            "slab_id": "SLAB-EXTREME-POS",
            "heat_id": "HEAT-901",
            "grade_code": "Q355B",
            "camera_id": "TOP_WIDE",
            "cast_ts": 1765001200.0,
            "ingest_ts": 1765001204.0,
            "raw_logit": 980.0,
            "features": {
                "crack_depth_mm": 3.4,
                "crack_length_mm": 180.0,
                "slab_temp_c": 970.0,
                "scale_thickness_um": 52.0,
                "illumination_lux": 14800.0,
            },
            "feature_units": {},
            "defect_class": "longitudinal_crack",
        }
    )
    records.append(
        {
            "slab_id": "SLAB-OOD-STEAM",
            "heat_id": "HEAT-901",
            "grade_code": "Q355B",
            "camera_id": "CORNER_OBLIQUE",
            "cast_ts": 1765001215.0,
            "ingest_ts": 1765001220.0,
            "raw_logit": -40.0,
            "features": {
                "crack_depth_mm": -999.0,
                "crack_length_mm": -999.0,
                "slab_temp_c": 1480.0,
                "scale_thickness_um": None,
                "illumination_lux": 99999.0,
            },
            "feature_units": {},
            "defect_class": "clean",
        }
    )

    initial = pipeline.evaluate_batch(records)

    # Publish stricter policy v2, evaluate under v2 to populate caches, then roll back to v1
    active_v1 = pipeline.ledger.get_active_policy("Q355B")
    published = pipeline.publish_policy(
        PolicyPublishRequest(
            grade_code="Q355B",
            expected_version=active_v1.version,
            temperature=1.05,
            slope=1.22,
            intercept=-0.10,
            spot_threshold=0.22,
            full_threshold=0.52,
            scrap_threshold=0.80,
            note="winter cooling tightening",
        )
    )
    pipeline.evaluate_batch(records[:8])
    rolled = pipeline.rollback_policy("Q355B", target_version=active_v1.version, reason="yield review")

    fb = LabFeedbackRecord(
        feedback_id="FB-DEMO-01",
        slab_id="SLAB-7-00001",
        grade_code="Q355B",
        confirmed_defect=True,
        event_ts=1765000100.0,
        arrival_ts=1765003000.0,
        source_note="ultrasonic test",
    )
    fb_res = pipeline.record_lab_feedback(fb)
    retract_res = pipeline.retract_lab_feedback("FB-DEMO-01", retracted_ts=1765004000.0, window_end_ts=1765001500.0)

    action_counts: dict[str, int] = {}
    for dec in initial["decisions"]:
        act = dec["action"]
        action_counts[act] = action_counts.get(act, 0) + 1

    return {
        "ok": True,
        "mode": "demo",
        "accepted_count": initial["accepted_count"],
        "quarantined_count": initial["quarantined_count"],
        "action_counts": action_counts,
        "published_version": published["policy"]["version"],
        "rollback_restored_version": rolled["policy"]["version"],
        "rollback_epoch": rolled["policy"]["policy_epoch"],
        "rollback_cache_invalidation": rolled["cache_invalidation"],
        "feedback_recorded_lab_count": fb_res["drift_report"]["lab_feedback_count"],
        "feedback_after_retract_lab_count": retract_res["drift_report"]["lab_feedback_count"],
        "health": pipeline.health_snapshot(),
    }


def run_bench(items: int, data_dir: str) -> dict[str, Any]:
    target_items = max(20, int(items))
    records = _generate_synthetic_slabs(count=target_items, seed=99)
    batch_size = 50
    latencies_ms: list[float] = []

    with tempfile.TemporaryDirectory(prefix="slab_bench_") as tmp_dir:
        bench_root = Path(data_dir) / f"bench_{int(time.time() * 1000)}" if data_dir else Path(tmp_dir)
        pipeline = SlabCalibrationPipeline(data_dir=bench_root)

        tracemalloc.start()
        t_start = time.perf_counter()
        processed = 0
        for start in range(0, target_items, batch_size):
            chunk = records[start : start + batch_size]
            c_start = time.perf_counter()
            res = pipeline.evaluate_batch(chunk)
            c_ms = (time.perf_counter() - c_start) * 1000.0
            per_item_ms = c_ms / max(1, len(chunk))
            latencies_ms.extend([per_item_ms] * len(chunk))
            processed += int(res["accepted_count"])
        elapsed_s = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))
    return {
        "ok": True,
        "mode": "bench",
        "items": processed,
        "elapsed_seconds": round(elapsed_s, 4),
        "throughput_items_per_sec": round(processed / elapsed_s, 2),
        "p95_item_latency_ms": round(latencies_ms[p95_idx], 4),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fuzz(seed: int, iterations: int, data_dir: str) -> dict[str, Any]:
    rng = random.Random(int(seed))
    engine = OrderFreeMomentEngine()
    checks_passed = 0
    quarantined_total = 0
    max_perm_diff = 0.0
    max_split_diff = 0.0
    extreme_checked = 0

    with tempfile.TemporaryDirectory(prefix="slab_fuzz_") as tmp_dir:
        base_dir = Path(data_dir) / f"fuzz_{seed}_{int(time.time() * 1000)}" if data_dir else Path(tmp_dir)
        for it in range(max(1, int(iterations))):
            # 1. Permutation & arbitrary split invariance on high-offset values
            offset = 1e9 if it % 2 == 0 else 0.0
            vals = [offset + rng.uniform(-5.0, 5.0) for _ in range(rng.randint(8, 36))]
            shuffled = list(vals)
            rng.shuffle(shuffled)

            m_orig = engine.summarize_channel("ch", vals)
            m_shuf = engine.summarize_channel("ch", shuffled)
            perm_diff = abs(m_orig.population_variance - m_shuf.population_variance)
            max_perm_diff = max(max_perm_diff, perm_diff)
            if perm_diff > 1e-6:
                raise AssertionError(f"permutation variance drift {perm_diff}")

            chunk_summaries = []
            cursor = 0
            while cursor < len(vals):
                step = rng.randint(1, 5)
                sub = vals[cursor : cursor + step]
                cursor += step
                chunk_summaries.append(engine.summarize_records("Q355B", [{"ch": x} for x in sub]))
            merged = engine.merge_chunks(chunk_summaries)
            split_diff = abs(m_orig.population_variance - merged.channels["ch"].population_variance)
            max_split_diff = max(max_split_diff, split_diff)
            if split_diff > 1e-6:
                raise AssertionError(f"chunk split variance drift {split_diff}")

            # 2. Extreme logit overflow/underflow safety
            for z in (-1e5, -1000.0, 0.0, 1000.0, 1e5):
                p = stable_sigmoid(z)
                if not math.isfinite(p) or not (0.0 <= p <= 1.0):
                    raise AssertionError(f"invalid sigmoid output {p} for {z}")
                sm = stable_softmax({"a": z, "b": z - 2.0, "c": -z})
                if not math.isclose(sum(sm.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                    raise AssertionError("softmax failed normalization")
                extreme_checked += 1

            # 3. Adversarial malformed record quarantine + end-to-end chunk equivalence
            if it < 4:
                p_full = SlabCalibrationPipeline(data_dir=base_dir / f"full_{it}")
                p_split = SlabCalibrationPipeline(data_dir=base_dir / f"split_{it}")
                sample = _generate_synthetic_slabs(count=18, seed=seed + it)
                adversarial = [
                    {"slab_id": "", "heat_id": "H", "grade_code": "Q355B", "camera_id": "TOP_WIDE", "cast_ts": 1.0, "raw_logit": 0.2},
                    {"slab_id": "BAD-CAM", "heat_id": "H", "grade_code": "Q355B", "camera_id": "UNKNOWN", "cast_ts": 1.0, "raw_logit": 0.2},
                    {"slab_id": "BAD-NAN", "heat_id": "H", "grade_code": "Q355B", "camera_id": "TOP_WIDE", "cast_ts": 1.0, "raw_logit": float("nan")},
                ]
                res_full = p_full.evaluate_batch(sample + adversarial)
                shuffled_sample = list(sample)
                rng.shuffle(shuffled_sample)
                res_split = p_split.evaluate_stream_chunked(shuffled_sample, chunk_sizes=[1, 3, 2, 5])
                quarantined_total += int(res_full["quarantined_count"])
                map_full = {d["slab_id"]: d for d in res_full["decisions"]}
                map_split = {d["slab_id"]: d for d in res_split["decisions"]}
                if set(map_full.keys()) != set(map_split.keys()):
                    raise AssertionError("decision slab sets diverged under chunked reorder")
                for sid, d_full in map_full.items():
                    d_split = map_split[sid]
                    if d_full["action"] != d_split["action"]:
                        raise AssertionError(f"action diverged for {sid}: {d_full['action']} vs {d_split['action']}")
                    if abs(d_full["calibrated_prob"] - d_split["calibrated_prob"]) > 1e-9:
                        raise AssertionError(f"prob diverged for {sid}")
            checks_passed += 1

    return {
        "ok": True,
        "mode": "fuzz",
        "seed": seed,
        "iterations": checks_passed,
        "quarantined_total": quarantined_total,
        "extreme_logit_checks": extreme_checked,
        "max_permutation_var_diff": max_perm_diff,
        "max_split_var_diff": max_split_diff,
        "invariants": {
            "permutation_equivalent": True,
            "chunk_split_equivalent": True,
            "extreme_logit_safe": True,
            "malformed_quarantined": quarantined_total > 0,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slab-defect-calib",
        description="Continuous casting slab defect confidence calibration and arbitration CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end slab calibration and rollback workflow")
    p_demo.add_argument("--data-dir", default=default_data_dir(), help="State storage directory")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=600, help="Number of synthetic slabs to evaluate")
    p_bench.add_argument("--data-dir", default=default_data_dir(), help="State storage directory")

    p_fuzz = sub.add_parser("fuzz", help="Run randomized invariance and adversarial verification")
    p_fuzz.add_argument("--seed", type=int, default=42, help="Random seed")
    p_fuzz.add_argument("--iterations", type=int, default=40, help="Number of randomized trials")
    p_fuzz.add_argument("--data-dir", default=default_data_dir(), help="State storage directory")

    p_serve = sub.add_parser("serve", help="Start HTTP calibration and policy server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port number")
    p_serve.add_argument("--data-dir", default=default_data_dir(), help="State storage directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo(args.data_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        payload = run_bench(args.items, args.data_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "fuzz":
        payload = run_fuzz(args.seed, args.iterations, args.data_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        pipeline = SlabCalibrationPipeline(data_dir=args.data_dir)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
