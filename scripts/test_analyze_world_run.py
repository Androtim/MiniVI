#!/usr/bin/env python3
"""Unit tests for `scripts/analyze-world-run.py`."""

from __future__ import annotations

import importlib.util
import pathlib
import struct
import sys
import tempfile
import unittest
import zlib

SCRIPT_PATH = pathlib.Path(__file__).with_name("analyze-world-run.py")
SPEC = importlib.util.spec_from_file_location("analyze_world_run", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules["analyze_world_run"] = MOD
SPEC.loader.exec_module(MOD)


def _write_rgb_png(path: pathlib.Path, w: int, h: int, rows: bytearray) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=3)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def make_textured_world_png(
    path: pathlib.Path,
    dark: bool = False,
    pure_black: bool = False,
    flat: bool = False,
    magenta: bool = False,
) -> None:
    w, h = 320, 180
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            if magenta:
                r, g, b = 255, 0, 255
            elif pure_black:
                r, g, b = 0, 0, 0
            elif flat:
                r, g, b = 90, 90, 90
            elif dark:
                r, g, b = (25, 25, 28) if (20 <= x <= 40 and 20 <= y <= 40) else (2, 2, 3)
            else:
                bx, by = (x // 4) * 4, (y // 4) * 4
                detail = ((x * 29 + y * 17) & 31)
                r = 60 + ((bx * 7 + by * 11) % 120) + detail
                g = 70 + ((bx * 3 + by * 13) % 110) + detail
                b = 65 + ((bx * 11 + by * 5) % 120) + detail
            rows.extend((r, g, b))
    _write_rgb_png(path, w, h, rows)


HEALTHY_LOG = """\
2026-11-28T03:00:00.000000Z INFO victory_gpu::tiles: host copies of title textures take the card's memory level by level (VICTORY_LEVELS_ON_DEMAND=1) tier=4 on=true floor_kb=256 all=true max_dim=2048
2026-11-28T03:00:01.000000Z INFO victory_gpu::host: 30.0 fps, 33.3 ms/frame (0.2 preparing: copies 0.0 ms 0.0 MB, textures 0.0 ms 0.0 MB; 0.0 on the GPU; 0.0 copying back 0.0 MB), 5 draws/frame, dropped 0 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 0.0 passes 0.0 ms; textures picked by index: 100 uploaded so far (10 MB), 0 waiting, 0 passed over unmapped
2026-11-28T03:00:10.000000Z INFO victory_gpu::capture: the first frame of 500 draws or more: frames 202 and 206 are captured frame=200
2026-11-28T03:00:15.000000Z INFO victory_gpu::host: 24.5 fps, 40.8 ms/frame (8.1 preparing: copies 1.5 ms 10.0 MB, textures 1.2 ms 12.0 MB; 28.0 on the GPU; 2.1 copying back 1.0 MB), 3200 draws/frame, dropped 2 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 1.0 ms; textures picked by index: 4000 uploaded so far (900 MB), 120 waiting, 10 passed over unmapped
2026-11-28T03:00:16.000000Z INFO victory_gpu::resource: card accounting: room true, the card 5400 MB in use of a budget of 6904 MB; host copies of textures the title fills: 5000 alive 1500 MB, of which 100 MB are levels whose title memory is not mapped (10 copies with such a level); title textures without a host copy: 100 never had one, 200 had one let go; of the host copies 1200 are made level by level and hold 450 MB of tiles
2026-11-28T03:00:17.000000Z INFO victory_gpu::host: new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: 120 times, 45.0 ms, the longest 2.1 ms
2026-11-28T03:00:20.000000Z INFO victory_gpu::host: 25.1 fps, 39.8 ms/frame (7.8 preparing: copies 1.4 ms 9.5 MB, textures 1.1 ms 10.0 MB; 27.1 on the GPU; 2.0 copying back 1.0 MB), 3400 draws/frame, dropped 1 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 1.0 ms; textures picked by index: 4200 uploaded so far (940 MB), 80 waiting, 10 passed over unmapped
2026-11-28T03:00:25.000000Z INFO victory_gpu::host: 25.4 fps, 39.4 ms/frame (7.5 preparing: copies 1.2 ms 9.0 MB, textures 1.0 ms 9.0 MB; 26.8 on the GPU; 1.9 copying back 1.0 MB), 3500 draws/frame, dropped 0 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 1.0 ms; textures picked by index: 4300 uploaded so far (960 MB), 60 waiting, 10 passed over unmapped
2026-11-28T03:00:26.000000Z INFO victory_gpu::resource: card accounting: room true, the card 5450 MB in use of a budget of 6904 MB; host copies of textures the title fills: 5100 alive 1520 MB, of which 90 MB are levels whose title memory is not mapped (10 copies with such a level); title textures without a host copy: 100 never had one, 200 had one let go; of the host copies 1250 are made level by level and hold 460 MB of tiles
2026-11-28T03:00:27.000000Z INFO victory_gpu::host: new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: 130 times, 52.0 ms, the longest 2.1 ms
"""

PARITY_SAMPLE_LOG = """\
2026-11-29T17:10:00Z INFO victory_gpu::host: card accounting: room false, the card 5650 MB in use of a budget of 6600 MB; host copies of textures the title fills: 100 alive 2000 MB, of which 0 MB are levels whose title memory is not mapped; of the host copies 0 are made level by level and hold 0 MB of tiles
2026-11-29T17:10:00Z INFO victory_gpu::host: texture blocks: 37 blocks (2368 MB), 637 MB of them free; by how full: 3 under a quarter (they hold 7 MB), 4 up to a half (108 MB), 10 up to three quarters (379 MB), 20 fuller (1234 MB); a new block: 6569 MB in use; since the start 37 blocks made, 12 blocks not made for want of room, 1 made without room, 2 given back
2026-11-29T17:10:01Z INFO victory_gpu::draw: a texture already on the card is brought up to date although the card has no room for new ones so_far=1500 slot=42
2026-11-29T17:10:01Z INFO victory_gpu::draw: decoration bakes' sources, since the start bakes=1024 sources=11556 current=8819 showed_another_view=926 no_host_copy=0 other_bytes=1785 host_written_published=26 not_mapped=0 failed=1
2026-11-29T17:10:01Z INFO victory_gpu::draw: flushed deferred texture stand-ins before decoration bake frame=10537 flushes=128 drained_ahead=10 flipped=748 promoted_from_lists=2460 settled=false
2026-11-29T17:10:02Z INFO victory_gpu::host: 12.0 fps, 83.33 ms/frame (18.0 preparing: copies 2.0 ms 10.0 MB; 50.0 on the GPU; 5.0 copying back 2.0 MB), 6500 draws/frame, dropped 10 without a host pipeline and 0 indirect; textures picked by index: 40000 uploaded so far (1500.0 MB), 1200 waiting, 50 passed over unmapped
2026-11-29T17:10:03Z INFO victory_gpu::host: 12.0 fps, 83.33 ms/frame (18.0 preparing: copies 2.0 ms 10.0 MB; 50.0 on the GPU; 5.0 copying back 2.0 MB), 6600 draws/frame, dropped 10 without a host pipeline and 0 indirect; textures picked by index: 41000 uploaded so far (1550.0 MB), 1100 waiting, 50 passed over unmapped
2026-11-29T17:10:04Z INFO victory_gpu::host: 12.0 fps, 83.33 ms/frame (18.0 preparing: copies 2.0 ms 10.0 MB; 50.0 on the GPU; 5.0 copying back 2.0 MB), 6700 draws/frame, dropped 10 without a host pipeline and 0 indirect; textures picked by index: 42000 uploaded so far (1600.0 MB), 1000 waiting, 50 passed over unmapped
"""


class AnalyzeWorldRunTests(unittest.TestCase):
    def _write_and_analyze(self, log_text: str, baseline: dict | None = None) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "run.log"
            p.write_text(log_text, encoding="utf-8")
            return MOD.analyze_run(p, allow_no_frames=True, baseline=baseline)

    def test_healthy_run_passes_all_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log = root / "err.log"
            frames = root / "frames"
            frames.mkdir()
            log.write_text(HEALTHY_LOG, encoding="utf-8")
            # Pre-world frame should be ignored cleanly even if dark.
            make_textured_world_png(frames / "frame-16.png", dark=True)
            make_textured_world_png(frames / "frame-206.png")
            make_textured_world_png(frames / "frame-230.png")

            summary = MOD.analyze_run(log, frames_dir=frames, expect_levels_on_demand=True)
            self.assertTrue(summary["ok"], summary["checks"])
            self.assertEqual(summary["performance"]["world_windows"], 3)
            self.assertEqual(summary["vram"]["levels_on_demand_alive_max"], 1250)
            self.assertEqual(summary["visuals"]["world_png_count"], 2)

    def test_catches_over_vram_waiting_textures_zero_tiled_and_mapped_stalls(self) -> None:
        broken_log = """\
2026-11-28T03:00:00.000000Z INFO victory_gpu::tiles: host copies of title textures take the card's memory level by level (VICTORY_LEVELS_ON_DEMAND=1) tier=4 on=true floor_kb=256 all=true max_dim=2048
2026-11-28T03:00:10.000000Z INFO victory_gpu::host: 5.5 fps, 181.0 ms/frame (40.0 preparing: copies 10.0 ms 40.0 MB, textures 2.0 ms 10.0 MB; 100.0 on the GPU; 35.0 copying back 5.0 MB), 4500 draws/frame, dropped 120 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 2.0 ms; textures picked by index: 65000 uploaded so far (20000 MB), 15000 waiting, 18000 passed over unmapped
2026-11-28T03:00:11.000000Z INFO victory_gpu::resource: card accounting: room false, the card 8000 MB in use of a budget of 6904 MB; host copies of textures the title fills: 7600 alive 3450 MB, of which 2550 MB are levels whose title memory is not mapped (2100 copies); of the host copies 0 are made level by level and hold 0 MB of tiles
2026-11-28T03:00:12.000000Z INFO victory_gpu::host: new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: 10000 times, 10000.0 ms, the longest 500.0 ms
2026-11-28T03:00:15.000000Z INFO victory_gpu::host: 5.8 fps, 172.0 ms/frame (38.0 preparing: copies 10.0 ms 40.0 MB, textures 2.0 ms 10.0 MB; 98.0 on the GPU; 34.0 copying back 5.0 MB), 4600 draws/frame, dropped 115 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 2.0 ms; textures picked by index: 65100 uploaded so far (20010 MB), 14000 waiting, 18100 passed over unmapped
2026-11-28T03:00:20.000000Z INFO victory_gpu::host: 6.0 fps, 166.0 ms/frame (36.0 preparing: copies 10.0 ms 40.0 MB, textures 2.0 ms 10.0 MB; 95.0 on the GPU; 33.0 copying back 5.0 MB), 4700 draws/frame, dropped 110 without a host pipeline (0 being made) and 0 indirect (0 of all these left out on purpose); heap buffers 1.0 passes 2.0 ms; textures picked by index: 65200 uploaded so far (20020 MB), 13500 waiting, 18200 passed over unmapped
2026-11-28T03:00:22.000000Z INFO victory_gpu::host: new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: 12500 times, 14000.0 ms, the longest 500.0 ms
"""
        with tempfile.TemporaryDirectory() as tmp:
            log = pathlib.Path(tmp) / "err.log"
            log.write_text(broken_log, encoding="utf-8")
            summary = MOD.analyze_run(log, allow_no_frames=True)
            self.assertFalse(summary["ok"])
            failed = {c["name"] for c in summary["checks"] if not c["ok"]}
            self.assertIn("VRAM within card budget", failed)
            self.assertIn("Texture streaming healthy", failed)
            self.assertIn("Residency stalls bounded", failed)

    def test_catches_visual_dark_flat_and_magenta_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log = root / "err.log"
            log.write_text(HEALTHY_LOG, encoding="utf-8")
            for mode in ("dark", "pure_black", "flat", "magenta"):
                fdir = root / mode
                fdir.mkdir()
                make_textured_world_png(
                    fdir / "frame-206.png",
                    dark=(mode == "dark"),
                    pure_black=(mode == "pure_black"),
                    flat=(mode == "flat"),
                    magenta=(mode == "magenta"),
                )
                summary = MOD.analyze_run(log, frames_dir=fdir)
                self.assertFalse(summary["ok"], f"{mode} frame should fail visual check")
                failed = {c["name"] for c in summary["checks"] if not c["ok"]}
                self.assertIn("Visual lighting & texture detail", failed)

    def test_black_fade_transition_does_not_mask_lit_world_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log = root / "err.log"
            fdir = root / "frames"
            fdir.mkdir()
            log.write_text(HEALTHY_LOG, encoding="utf-8")
            for idx in range(210, 214):
                make_textured_world_png(fdir / f"frame-{idx}.png")
            for idx in range(220, 224):
                make_textured_world_png(fdir / f"frame-{idx}.png", pure_black=True)
            summary = MOD.analyze_run(log, frames_dir=fdir)
            self.assertTrue(summary["ok"], summary["checks"])
            self.assertEqual(summary["visuals"]["world_png_count"], 8)
            self.assertEqual(summary["visuals"]["lit_png_count"], 4)
            self.assertEqual(summary["visuals"]["black_transition_count"], 4)

    def test_ab_comparison_catches_fps_vram_and_lighting_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log_a = root / "a.log"
            frames_a = root / "frames_a"
            frames_a.mkdir()
            log_a.write_text(HEALTHY_LOG, encoding="utf-8")
            make_textured_world_png(frames_a / "frame-206.png")
            baseline = MOD.analyze_run(log_a, frames_dir=frames_a)

            # Build B drops FPS to 15, pushes VRAM +400 MB, and goes flat/dark.
            log_b = root / "b.log"
            frames_b = root / "frames_b"
            frames_b.mkdir()
            regressed = (
                HEALTHY_LOG.replace("25.1 fps", "15.0 fps")
                .replace("25.4 fps", "15.2 fps")
                .replace("24.5 fps", "14.8 fps")
                .replace("5450 MB", "5850 MB")
            )
            log_b.write_text(regressed, encoding="utf-8")
            make_textured_world_png(frames_b / "frame-206.png", flat=True)
            current = MOD.analyze_run(log_b, frames_dir=frames_b, baseline=baseline)
            self.assertFalse(current["ok"])
            failed = {c["name"] for c in current["checks"] if not c["ok"]}
            self.assertIn("A/B FPS non-regression", failed)
            self.assertIn("A/B VRAM non-regression", failed)
            self.assertIn("A/B Lighting/detail non-regression", failed)

    def test_skips_preworld_pngs_when_world_never_reached(self) -> None:
        preworld_only = (
            "2026-11-28T03:00:01.000000Z INFO victory_gpu::host: 140.0 fps, 7.1 ms/frame "
            "(0.1 preparing: copies 0.0 ms 0.0 MB, textures 0.0 ms 0.0 MB; 0.0 on the GPU; "
            "0.0 copying back 0.0 MB), 1 draws/frame, dropped 0 without a host pipeline "
            "(0 being made) and 0 indirect (0 of all these left out on purpose); textures picked by index: "
            "64 uploaded so far (5 MB), 59 waiting, 0 passed over unmapped\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log = root / "err.log"
            frames = root / "frames"
            frames.mkdir()
            log.write_text(preworld_only, encoding="utf-8")
            make_textured_world_png(frames / "frame-16.png")
            summary = MOD.analyze_run(log, frames_dir=frames)
            self.assertFalse(summary["ok"])
            self.assertEqual(summary["visuals"]["world_png_count"], 0)

    def test_parses_30fps_parity_no_room_pool_and_bakes(self) -> None:
        s = self._write_and_analyze(PARITY_SAMPLE_LOG)
        self.assertEqual(s["performance"]["target_fps"], 30.0)
        self.assertEqual(s["performance"]["fps_pct_of_30"], 40.0)
        self.assertEqual(s["performance"]["ms_over_33_3"], 50.0)
        self.assertEqual(s["vram"]["no_room_reuploads_max"], 1500)
        self.assertEqual(s["vram"]["pool_blocks"], 37)
        self.assertEqual(s["vram"]["pool_free_mb"], 637)
        self.assertEqual(s["vram"]["pool_not_made"], 12)
        self.assertEqual(s["vram"]["pool_given_back"], 2)
        self.assertEqual(s["bakes"]["bakes"], 1024)
        self.assertEqual(s["bakes"]["other_bytes"], 1785)
        self.assertEqual(s["bakes"]["showed_another_view"], 926)
        self.assertEqual(s["bakes"]["failed"], 1)
        self.assertEqual(s["bakes"]["flush_count"], 128)
        self.assertEqual(s["bakes"]["flush_unsettled_events"], 1)

    def test_ab_no_room_and_bake_regression_gates(self) -> None:
        base = self._write_and_analyze(PARITY_SAMPLE_LOG)
        ok = self._write_and_analyze(PARITY_SAMPLE_LOG, baseline=base)
        gate_names = {c["name"]: c["ok"] for c in ok["checks"]}
        self.assertTrue(gate_names["A/B No-room starvation non-regression"])
        self.assertTrue(gate_names["A/B Decoration bake sources non-regression"])

        regressed_log = PARITY_SAMPLE_LOG.replace("so_far=1500", "so_far=5000").replace("other_bytes=1785", "other_bytes=2000")
        bad = self._write_and_analyze(regressed_log, baseline=base)
        bad_gates = {c["name"]: c["ok"] for c in bad["checks"]}
        self.assertFalse(bad_gates["A/B No-room starvation non-regression"])
        self.assertFalse(bad_gates["A/B Decoration bake sources non-regression"])
        self.assertFalse(bad["ok"])

    def test_ab_pipeline_drop_spike_and_unsettled_bake_flush_gates(self) -> None:
        base = self._write_and_analyze(PARITY_SAMPLE_LOG)
        ok = self._write_and_analyze(PARITY_SAMPLE_LOG, baseline=base)
        ok_gates = {c["name"]: c["ok"] for c in ok["checks"]}
        self.assertTrue(ok_gates["A/B Pipeline drops non-regression"])
        self.assertTrue(ok_gates["A/B Decoration bake sources non-regression"])

        # Spike in a single window keeps median at 10 but pushes max_dropped_no_pipeline to 50.
        spike_log = PARITY_SAMPLE_LOG.replace(
            "6700 draws/frame, dropped 10 without a host pipeline",
            "6700 draws/frame, dropped 50 without a host pipeline",
        )
        # Add an extra settled=false flush event while leaving other_bytes/showed_another_view/failed unchanged.
        unsettled_line = (
            "2026-11-29T17:10:02Z INFO victory_gpu::draw: flushed deferred texture stand-ins "
            "before decoration bake frame=10540 flushes=129 drained_ahead=8 flipped=749 "
            "promoted_from_lists=2461 settled=false\n"
        )
        regressed = self._write_and_analyze(spike_log + unsettled_line, baseline=base)
        bad_gates = {c["name"]: c["ok"] for c in regressed["checks"]}
        self.assertEqual(regressed["performance"]["median_dropped_no_pipeline"], 10.0)
        self.assertEqual(regressed["performance"]["max_dropped_no_pipeline"], 50)
        self.assertFalse(bad_gates["A/B Pipeline drops non-regression"])
        self.assertFalse(bad_gates["A/B Decoration bake sources non-regression"])
        self.assertFalse(regressed["ok"])

        # Unsettled flush regressions are also caught when decoration bakes' sources count is 0.
        no_bakes_base_log = (
            "2026-11-29T17:10:02Z INFO victory_gpu::host: 12.0 fps, 83.33 ms/frame "
            "(18.0 preparing: copies 2.0 ms 10.0 MB; 50.0 on the GPU; 5.0 copying back 2.0 MB), "
            "6500 draws/frame, dropped 10 without a host pipeline and 0 indirect; "
            "textures picked by index: 40000 uploaded so far (1500.0 MB), 1200 waiting, 50 passed over unmapped\n"
            "2026-11-29T17:10:02Z INFO victory_gpu::resource: card accounting: room true, "
            "the card 5650 MB in use of a budget of 6600 MB; host copies of textures the title fills: "
            "100 alive 2000 MB, of which 0 MB are levels whose title memory is not mapped; "
            "of the host copies 0 are made level by level and hold 0 MB of tiles\n"
            "2026-11-29T17:10:02Z INFO victory_gpu::host: new card memory waited for until it is mapped "
            "(VICTORY_WAIT_RESIDENT=0: not), since the start: 10 times, 5.0 ms, the longest 1.0 ms\n"
        )
        no_bakes_base = self._write_and_analyze(no_bakes_base_log)
        no_bakes_reg = self._write_and_analyze(no_bakes_base_log + unsettled_line, baseline=no_bakes_base)
        no_bakes_gates = {c["name"]: c["ok"] for c in no_bakes_reg["checks"]}
        self.assertFalse(no_bakes_gates["A/B Decoration bake sources non-regression"])


if __name__ == "__main__":
    unittest.main()
