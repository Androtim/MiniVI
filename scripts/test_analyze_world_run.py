#!/usr/bin/env python3
"""Unit tests for scripts/analyze-world-run.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("analyze_world_run", SCRIPT_DIR / "analyze-world-run.py")
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


SAMPLE_LOG = """\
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
            p = Path(tmp) / "run.log"
            p.write_text(log_text, encoding="utf-8")
            return MOD.analyze_run(p, allow_no_frames=True, baseline=baseline)

    def test_parses_30fps_parity_no_room_pool_and_bakes(self) -> None:
        s = self._write_and_analyze(SAMPLE_LOG)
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
        base = self._write_and_analyze(SAMPLE_LOG)
        ok = self._write_and_analyze(SAMPLE_LOG, baseline=base)
        gate_names = {c["name"]: c["ok"] for c in ok["checks"]}
        self.assertTrue(gate_names["A/B No-room starvation non-regression"])
        self.assertTrue(gate_names["A/B Decoration bake sources non-regression"])

        regressed_log = SAMPLE_LOG.replace("so_far=1500", "so_far=5000").replace("other_bytes=1785", "other_bytes=2000")
        bad = self._write_and_analyze(regressed_log, baseline=base)
        bad_gates = {c["name"]: c["ok"] for c in bad["checks"]}
        self.assertFalse(bad_gates["A/B No-room starvation non-regression"])
        self.assertFalse(bad_gates["A/B Decoration bake sources non-regression"])
        self.assertFalse(bad["ok"])


if __name__ == "__main__":
    unittest.main()
