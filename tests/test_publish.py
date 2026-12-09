import json
import tempfile
import unittest
from pathlib import Path

from pipeline.publish import build, changes, dirty_publish_files


def make_repo(root: Path) -> None:
    player = root / "player"
    (player / "thekas").mkdir(parents=True)
    for name in ("index.html", "basics.html"):
        (player / name).write_text(f"<!doctype html>{name}")
    (player / "ragas.json").write_text("{}")
    (player / "thekas" / "thekas.json").write_text("{}")
    (player / "thekas" / "teentaal.flac").write_bytes(b"fLaC")
    (player / "catalog.json").write_text(json.dumps([
        {"id": "todi-ashwini-bhide", "title": "Todi"},
        {"id": "marwa-maya-motagaonkar", "title": "Marwa"},
        {"id": "desh-kalyan-chattopadhyay", "title": "Desh"},
    ]))
    (root / "deploy").mkdir()
    (root / "deploy" / "vercel.json").write_text("{}")
    (root / "deploy" / "api" / "wah").mkdir(parents=True)
    (root / "deploy" / "api" / "wah" / "[slug].js").write_text("module.exports = () => {};")
    for slug in ("todi-ashwini-bhide", "marwa-maya-motagaonkar", "desh-kalyan-chattopadhyay"):
        d = root / "data" / slug
        d.mkdir(parents=True)
        (d / "performance.json").write_text(json.dumps({
            "title": slug,
            "audio": "local.mp3",
            "sa_estimate": {"sa_hz": 200.0, "audio_used": "/Users/dev/secret/work/no_vocals.wav"},
            "pipeline": {"isolate": {"vocals": "/Users/dev/secret/work/vocals.wav"}},
        }))
        (d / "sam.json").write_text("[]")
        (d / "feedback.json").write_text('[{"text": "private"}]')
        (d / "wah.json").write_text('[{"t": 12.5}]')
        (d / "local.mp3").write_bytes(b"ID3")


class Publish(unittest.TestCase):
    def test_build_is_read_only_and_carries_only_published_recordings(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            root, out = Path(a), Path(b)
            make_repo(root)
            build(root, out, ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])

            self.assertEqual(json.loads((out / "config.json").read_text()), {"readonly": True})
            catalog = json.loads((out / "catalog.json").read_text())
            self.assertEqual([c["id"] for c in catalog],
                             ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])
            self.assertEqual(sorted(p.name for p in (out / "data").iterdir()),
                             ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])
            todi = out / "data" / "todi-ashwini-bhide"
            # the local app's feedback and Wah!s stay local
            self.assertEqual(sorted(p.name for p in todi.iterdir()), ["performance.json", "sam.json"])
            perf_text = (todi / "performance.json").read_text()
            perf = json.loads(perf_text)
            self.assertEqual(perf["audio"],
                             "https://archive.org/download/dni.ncaa.SKSS-T208-AC/SKSS-T208-AC_SIDE_A.mp3")
            self.assertNotIn("pipeline", perf)
            self.assertNotIn("audio_used", perf["sa_estimate"])
            self.assertNotIn("/Users/", perf_text)
            self.assertTrue((out / "thekas" / "teentaal.flac").is_file())
            self.assertFalse((out / "serve.py").exists())
            # the Wah! endpoint, told which recordings it may accept
            self.assertTrue((out / "api" / "wah" / "[slug].js").is_file())
            self.assertEqual(json.loads((out / "api" / "_tracks.json").read_text()),
                             ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])

    def test_unknown_recording_stops_the_publish(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            root = Path(a)
            make_repo(root)
            with self.assertRaises(SystemExit) as cm:
                build(root, Path(b), ["no-such-recording"])
            self.assertIn("no-such-recording", str(cm.exception))

    def test_changes_ignores_the_vercel_link(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            built, out = Path(a), Path(b)
            (built / "index.html").write_text("new")
            (out / "index.html").write_text("old")
            (out / "stale.json").write_text("{}")
            (out / ".vercel").mkdir()
            (out / ".vercel" / "project.json").write_text("{}")
            self.assertEqual(changes(built, out), ([], ["index.html"], ["stale.json"]))

    def test_dirty_publish_files_detects_uncommitted_published_edits(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(root)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

            slugs = ["todi-ashwini-bhide"]
            self.assertEqual(dirty_publish_files(root, slugs), [])

            # Editing an unpublished track should not block publishing
            (root / "data" / "desh-kalyan-chattopadhyay" / "sam.json").write_text("[1]")
            self.assertEqual(dirty_publish_files(root, slugs), [])

            # Editing a published track or player file MUST be caught
            (root / "player" / "index.html").write_text("<!doctype html>edited")
            (root / "data" / "todi-ashwini-bhide" / "sam.json").write_text("[2]")
            dirty = dirty_publish_files(root, slugs)
            self.assertIn("player/index.html", dirty)
            self.assertIn("data/todi-ashwini-bhide/sam.json", dirty)


if __name__ == "__main__":
    unittest.main()
