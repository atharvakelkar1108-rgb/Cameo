import ast
import importlib.util
import io
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("push_to_pi", ROOT / "scripts" / "push_to_pi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_runner(cmd, input=None):
    """Stand-in for `ssh host <command>`: run the remote command on this machine."""
    return subprocess.run(["bash", "-c", cmd[2]], input=input, capture_output=True)


class PushToPiTests(unittest.TestCase):
    def setUp(self):
        self.push = load()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.src = self.tmp / "project"
        self.dst = self.tmp / "pi home" / "cameo"          # a path with a space on purpose
        for name, data in {
            "utils/a.py": b"print('a')\r\n",
            "scripts/pi/run.sh": b"#!/usr/bin/env bash\r\necho hi\r\n",
            "scripts/pi/other.sh": b"echo other\n",
        }.items():
            path = self.src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.dst.mkdir(parents=True)
        self.files = ["utils/a.py", "scripts/pi/run.sh", "scripts/pi/other.sh"]
        self.lines = []

    def run_push(self, **kw):
        return self.push.push("user@pi", self.src, self.files, str(self.dst),
                              runner=local_runner, out=self.lines.append, **kw)

    def test_files_arrive_with_unix_line_endings_and_are_verified(self):
        self.assertTrue(self.run_push())
        self.assertEqual((self.dst / "utils/a.py").read_bytes(), b"print('a')\n")
        self.assertEqual((self.dst / "scripts/pi/run.sh").read_bytes(),
                         b"#!/usr/bin/env bash\necho hi\n")           # CRLF removed
        self.assertTrue((self.dst / self.push.MANIFEST).exists())
        self.assertTrue(any("checksums verified" in l for l in self.lines))

    def test_shell_scripts_become_executable(self):
        self.run_push()
        self.assertTrue((self.dst / "scripts/pi/run.sh").stat().st_mode & 0o111)

    def test_a_checksum_mismatch_is_reported_as_failure(self):
        good_build = self.push.build_archive

        def tampered(root, files):
            archive, manifest = good_build(root, files)
            # corrupt one manifest line so the Pi-side check must fail
            bad = manifest.replace(manifest[:8], "deadbeef", 1)
            buffer = io.BytesIO()
            with tarfile.open(fileobj=io.BytesIO(archive)) as src, \
                 tarfile.open(fileobj=buffer, mode="w") as out:
                for member in src.getmembers():
                    data = src.extractfile(member).read()
                    if member.name == self.push.MANIFEST:
                        data = bad.encode()
                        member.size = len(data)
                    out.addfile(member, io.BytesIO(data))
            return buffer.getvalue(), bad

        self.push.build_archive = tampered
        self.assertFalse(self.run_push())
        self.assertTrue(any("Push FAILED" in l for l in self.lines))

    def test_missing_remote_folder_fails_clearly(self):
        ok = self.push.push("user@pi", self.src, self.files, str(self.tmp / "nope"),
                            runner=local_runner, out=self.lines.append)
        self.assertFalse(ok)
        self.assertTrue(any("does not exist on the Pi" in l for l in self.lines))

    def test_missing_local_file_is_named(self):
        ok = self.push.push("user@pi", self.src, self.files + ["utils/ghost.py"],
                            str(self.dst), runner=local_runner, out=self.lines.append)
        self.assertFalse(ok)
        self.assertIn("utils/ghost.py", " ".join(self.lines))

    def test_dry_run_sends_nothing(self):
        calls = []
        ok = self.push.push("user@pi", self.src, self.files, str(self.dst),
                            runner=lambda *a, **k: calls.append(a), out=self.lines.append,
                            dry_run=True)
        self.assertTrue(ok)
        self.assertEqual(calls, [])
        self.assertTrue(any("(dry run)" in l for l in self.lines))

    def test_remote_dir_quoting_keeps_tilde_expansion(self):
        q = self.push.quote_remote_dir
        self.assertEqual(q("~/cameo"), "~/cameo")
        self.assertEqual(q("~/my project"), "~/'my project'")
        self.assertEqual(q("/home/a b/c"), "'/home/a b/c'")
        self.assertEqual(q("~"), "~")

    def test_archive_uses_relative_forward_slash_paths(self):
        archive, _ = self.push.build_archive(self.src, self.files)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            names = tar.getnames()
        self.assertIn("scripts/pi/run.sh", names)
        self.assertTrue(all(not n.startswith("/") and "\\" not in n for n in names))


class RealFileListTests(unittest.TestCase):
    """The push list must cover everything the Pi-side code imports."""

    def test_all_listed_files_exist(self):
        push = load()
        for name in push.PI_FILES:
            self.assertTrue((ROOT / name).exists(), name)

    def test_push_list_covers_the_import_closure_of_the_pi_scripts(self):
        push = load()
        todo = [ROOT / "scripts/pi/camera_events.py", ROOT / "scripts/pi/timelapse.py"]
        seen = set()
        while todo:
            path = todo.pop()
            if path in seen:
                continue
            seen.add(path)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                mods = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module)
                if isinstance(node, ast.Import):
                    mods += [a.name for a in node.names]
                for module in mods:
                    if module.startswith("utils"):
                        target = ROOT / (module.replace(".", "/") + ".py")
                        if target.exists():
                            todo.append(target)
        needed = {str(p.relative_to(ROOT)).replace("\\", "/") for p in seen}
        self.assertTrue(needed <= set(push.PI_FILES), needed - set(push.PI_FILES))

    def test_dry_run_on_the_real_project_works(self):
        push = load()
        lines = []
        self.assertTrue(push.push("user@pi", dry_run=True, out=lines.append))
        self.assertTrue(any("utils/event_runner.py" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
