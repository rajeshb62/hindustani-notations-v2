"""Voice separation: piece length, one-at-a-time lock, and stem caching. No model is loaded."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from pipeline import isolate as iso

GB = 1024**3


class Isolate(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.audio = self.dir / "side.mp3"
        self.audio.write_bytes(b"audio")
        for p in (mock.patch.object(iso, "LOCK_PATH", self.dir / "sep.lock"), mock.patch.dict(os.environ)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("SEPARATOR_CHUNK_SECONDS", None)
        self.cmds = []

    def fake_run(self, cmd, check):
        self.cmds.append(cmd)
        out = Path(cmd[cmd.index("--output_dir") + 1])
        for stem in ("vocals", "other"):
            (out / f"side_({stem}).wav").write_bytes(stem.encode())
        return subprocess.CompletedProcess(cmd, 0)

    def separate(self, ram):
        with mock.patch.object(iso, "_ram_bytes", return_value=ram), \
                mock.patch.object(iso.subprocess, "run", side_effect=self.fake_run):
            return iso.isolate(self.audio, self.dir / "work")

    def test_small_machine_separates_in_pieces_and_records_it(self):
        self.separate(8 * GB)
        cmd = self.cmds[0]
        self.assertEqual(cmd[cmd.index("--chunk_duration") + 1], "600")
        marker = json.loads((self.dir / "work" / "separation.json").read_text())
        self.assertEqual(marker["chunk_duration_s"], 600)

    def test_large_machine_command_is_unchanged(self):
        info = self.separate(16 * GB)
        self.assertNotIn("--chunk_duration", self.cmds[0])
        self.assertNotIn("chunk_duration_s", info)

    def test_override(self):
        os.environ["SEPARATOR_CHUNK_SECONDS"] = "0"
        self.assertEqual(iso.chunk_seconds(), 0)
        os.environ["SEPARATOR_CHUNK_SECONDS"] = "300"
        self.assertEqual(iso.chunk_seconds(), 300)

    def test_stems_made_before_this_change_are_reused(self):
        work = self.dir / "work"
        work.mkdir()
        for name in ("vocals.wav", "no_vocals.wav"):
            (work / name).write_bytes(b"x")
        (work / "separation.json").write_text(json.dumps(
            {"model": f"{iso.ROFORMER}@overlap{iso.ROFORMER_OVERLAP}", "separator": "roformer"}))
        self.assertTrue(self.separate(8 * GB)["skipped"])
        self.assertEqual(self.cmds, [])

    def test_waits_for_a_separation_in_another_process(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", "import fcntl,sys\nf=open(sys.argv[1],'w')\nfcntl.flock(f,fcntl.LOCK_EX)\n"
             "print('held',flush=True)\nsys.stdin.read()", str(iso.LOCK_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(holder.stdout.close)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        t = threading.Thread(target=self.separate, args=(8 * GB,))
        t.start()
        t.join(0.5)
        self.assertTrue(t.is_alive())
        self.assertEqual(self.cmds, [])
        holder.stdin.close()
        holder.wait(10)
        t.join(10)
        self.assertEqual(len(self.cmds), 1)


if __name__ == "__main__":
    unittest.main()
