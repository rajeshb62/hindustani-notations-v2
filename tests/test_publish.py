import json
import tempfile
import unittest
from pathlib import Path

from pipeline.publish import build, changes, dirty_publish_files, live_verify_paths, stale_upstream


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
    (root / "deploy" / "api" / "head").mkdir(parents=True)
    (root / "deploy" / "api" / "head" / "[slug].js").write_text("module.exports = () => {};")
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
            self.assertTrue((out / "api" / "head" / "[slug].js").is_file())
            self.assertEqual(json.loads((out / "api" / "_tracks.json").read_text()),
                             ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])
            audio_manifest = json.loads((out / "api" / "_audio.json").read_text())
            self.assertEqual(sorted(audio_manifest.keys()),
                             ["marwa-maya-motagaonkar", "todi-ashwini-bhide"])
            self.assertEqual(audio_manifest["todi-ashwini-bhide"]["frameBytes"], 384)
            self.assertEqual(audio_manifest["todi-ashwini-bhide"]["headBytes"] % 384, 0)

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

    def test_build_packs_notes_bundles_overlays_and_splits_detail(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            root, out = Path(a), Path(b)
            make_repo(root)
            d = root / "data" / "todi-ashwini-bhide"
            (d / "performance.json").write_text(json.dumps({
                "title": "Todi",
                "audio": "local.mp3",
                "sa_hz": 235.1,
                "notes": [
                    {"t": 1.25, "dur": 0.4, "hz": 235.1, "conf": 0.85, "swara": "S", "octave": 0, "snap_quality": 0.9},
                    {"t": 1.75, "dur": 0.12, "hz": 264.5, "conf": 0.62, "swara": "R", "octave": 0, "orn": 1, "glide": 0.04, "raga_only": 1},
                ],
                "removed_notes": [{"t": 0.1, "dur": 0.05, "hz": 100.0}],
                "hear_notes": [{"t": 1.75, "dur": 0.05, "hz": 264.5, "conf": 0.6}, {"t": 1.8, "dur": 0.07, "hz": 280.0, "conf": 0.5}],
                "contour": {"step": 0.01, "runs": [[1.25, [0, 2, 5, 3, -1] * 40]]},
                "envelope": {"step": 0.02, "ref_db": -19.5, "b64": "AAAA"},
                "pipeline": {"secret": "/Users/dev/x"},
            }))
            (d / "sam.json").write_text(json.dumps({"sams": [{"t": 10.5}, {"t": 22.3}]}))
            (d / "taal.json").write_text(json.dumps({"sections": [{"start": 0, "taal": "teentaal", "matras": 16}]}))

            build(root, out, ["todi-ashwini-bhide"])

            todi = out / "data" / "todi-ashwini-bhide"
            perf = json.loads((todi / "performance.json").read_text())
            self.assertNotIn("notes", perf)
            self.assertNotIn("removed_notes", perf)
            self.assertNotIn("contour", perf)
            self.assertNotIn("envelope", perf)
            self.assertEqual(perf["envelope_ref_db"], -19.5)
            self.assertTrue(perf["detail"].startswith("detail.json?v="))
            self.assertEqual(perf["notes_p"]["dt"], [1250, 500])
            self.assertEqual(perf["notes_p"]["d"], [400, 120])
            self.assertEqual(perf["notes_p"]["dh"], [2351, 294])
            self.assertEqual(perf["notes_p"]["f"], [0, 1 | 4 | 8])
            self.assertEqual(perf["notes_p"]["g"], [40])
            self.assertEqual(perf["overlay"]["sam"]["sams"], [10.5, 22.3])
            self.assertEqual(perf["overlay"]["taal"]["sections"][0]["taal"], "teentaal")
            self.assertEqual(len(perf["pitch_range"]), 2)

            detail = json.loads((todi / "detail.json").read_text())
            self.assertEqual(detail["envelope"]["b64"], "AAAA")
            self.assertEqual(detail["contour_p"]["druns"][0][0], 125)
            self.assertEqual(detail["contour_p"]["druns"][0][1][:5], [0, 2, 3, -2, -4])
            self.assertNotIn("hear_notes", perf)                        # Notes-mode notes ride with the lazy detail
            self.assertEqual(detail["hear_notes_p"]["dt"], [1750, 50])

            cat = json.loads((out / "catalog.json").read_text())
            self.assertTrue(cat[0]["bundled"])

    def test_build_inlines_bootstrap_and_minifies_html(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            root, out = Path(a), Path(b)
            make_repo(root)
            (root / "player" / "catalog.json").write_text(json.dumps([
                {"id": "todi-ashwini-bhide", "title": "Todi", "path": "./data/todi-ashwini-bhide/performance.json"},
            ]))
            (root / "player" / "index.html").write_text(
                "<!doctype html><html><head><!-- html comment --><style>/* css */ body { color: #fff; }</style></head>"
                "<body><script>\n  // js comment\n  const x = 'https://archive.org/x';\n</script></body></html>"
            )
            (root / "player" / "basics.html").write_text(
                "<!doctype html><html><head><style>body{margin:0}</style></head><body>hi</body></html>"
            )
            build(root, out, ["todi-ashwini-bhide"])

            idx = (out / "index.html").read_text()
            self.assertIn('id="hn-boot"', idx)
            self.assertIn("window.__hnPrefetch", idx)
            self.assertIn("window.__hnHeadPrefetch", idx)
            self.assertIn("https://archive.org/x", idx)
            self.assertNotIn("html comment", idx)
            self.assertNotIn("/* css */", idx)
            self.assertNotIn("// js comment", idx)

            basics = (out / "basics.html").read_text()
            self.assertIn('id="hn-thekas"', basics)

            cat = json.loads((out / "catalog.json").read_text())
            self.assertRegex(cat[0]["path"], r"^\./data/todi-ashwini-bhide/performance\.json\?v=[0-9a-f]{8}$")
            self.assertTrue(cat[0]["audio_sources"][0].startswith("https://ia601806.us.archive.org/"))
            self.assertEqual(cat[0]["audio_sources"][-1],
                             "https://archive.org/download/dni.ncaa.SKSS-T208-AC/SKSS-T208-AC_SIDE_A.mp3")
            self.assertEqual(cat[0]["audio_bytes"], 29272320)
            self.assertEqual(cat[0]["head_url"], "/api/head/todi-ashwini-bhide?v=29272320")
            self.assertEqual(cat[0]["audio_frame_bytes"], 384)
            self.assertAlmostEqual(cat[0]["audio_frame_dur"], 0.024)
            self.assertGreater(cat[0]["duration"], 1800)
            self.assertIn('<link rel="preconnect" href="https://ia601806.us.archive.org" crossorigin/>', idx)

    def test_stale_upstream_detects_commits_behind_remote(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            remote = base / "remote.git"
            c1, c2 = base / "c1", base / "c2"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
            subprocess.run(["git", "init", "-q", str(c1)], check=True)
            subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=c1, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=c1, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=c1, check=True)
            (c1 / "a.txt").write_text("v1")
            subprocess.run(["git", "add", "a.txt"], cwd=c1, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=c1, check=True)
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=c1, text=True).strip()
            subprocess.run(["git", "push", "-q", "-u", "origin", branch], cwd=c1, check=True)

            # Up to date
            behind, upstream = stale_upstream(c1, fetch=True)
            self.assertEqual(behind, 0)
            self.assertEqual(upstream, f"origin/{branch}")

            # Another clone pushes a commit ahead
            subprocess.run(["git", "clone", "-q", str(remote), str(c2)], check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=c2, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=c2, check=True)
            (c2 / "a.txt").write_text("v2")
            subprocess.run(["git", "commit", "-q", "-am", "upstream change"], cwd=c2, check=True)
            subprocess.run(["git", "push", "-q", "origin", branch], cwd=c2, check=True)

            behind, upstream = stale_upstream(c1, fetch=True)
            self.assertEqual(behind, 1)
            self.assertEqual(upstream, f"origin/{branch}")

    def test_live_verify_paths_includes_changed_data_files_and_skips_non_static(self):
        paths = live_verify_paths([
            "index.html",
            "api/_tracks.json",
            "api/_audio.json",
            "api/wah/[slug].js",
            "api/head/[slug].js",
            "vercel.json",
            ".gitignore",
            "data/yaman-madhav-umdekar/expression.json",
            "data/yaman-madhav-umdekar/performance.json",
        ])
        self.assertIn("data/yaman-madhav-umdekar/expression.json", paths)
        self.assertIn("data/yaman-madhav-umdekar/performance.json", paths)
        self.assertNotIn("api/_tracks.json", paths)
        self.assertNotIn("api/_audio.json", paths)
        self.assertNotIn("api/wah/[slug].js", paths)
        self.assertNotIn("api/head/[slug].js", paths)
        self.assertNotIn("vercel.json", paths)
        self.assertNotIn(".gitignore", paths)
        self.assertEqual(len(paths), len(set(paths)))


if __name__ == "__main__":
    unittest.main()
