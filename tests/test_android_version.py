"""Exercise Android versioning in disposable repositories."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def shell_executable():
    """Find Git for Windows' POSIX shell, or use the shell available on Unix."""
    if sys.platform == "win32":
        git = pathlib.Path(shutil.which("git")).resolve()
        candidate = git.parent.parent / "bin" / "sh.exe"
        if candidate.is_file():
            return str(candidate)
    shell = shutil.which("sh")
    if not shell:
        raise unittest.SkipTest("POSIX shell required to exercise the Git hook")
    return shell


class VersionHookTest(unittest.TestCase):
    def test_build_snapshot_without_hooks_and_after_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

            git("init", "-q", "-b", "dev")
            git("config", "user.name", "Version test")
            git("config", "user.email", "test@example.invalid")
            git("config", "core.hooksPath", ".no-hooks")
            (root / "android").mkdir()
            version = root / "android/PORT_VERSION"
            script = root / "android/update-version.py"
            shutil.copy(ROOT / "android/update-version.py", script)
            version.write_text("0.9.29\n43\n")
            git("add", "android")
            git("commit", "-qm", "base")
            git("checkout", "-qb", "feature")
            version.write_text("0.9.30\n44\n")
            git("commit", "-qam", "feature")
            git("checkout", "-q", "dev")
            git("commit", "--allow-empty", "-qm", "independent change")
            git("merge", "--no-ff", "-qm", "merge feature", "feature")
            command = [sys.executable, script]
            subprocess.check_call([*command, "--check"])
            git("commit", "--allow-empty", "-qm", "change without hook")
            snapshot = root / "android-version.txt"
            build = [*command, "--output", snapshot]
            env = os.environ.copy()
            env.pop("XRAY_ANDROID_VERSION_CODE", None)
            subprocess.check_call(build, env=env)
            self.assertEqual(snapshot.read_bytes(), b"0.9.31\n45\n")
            subprocess.check_call([*build, "--check"], env=env)
            git("commit", "--allow-empty", "-qm", "change while packaging")
            self.assertNotEqual(subprocess.run([*build, "--check"], env=env, capture_output=True).returncode, 0)
            env["XRAY_ANDROID_VERSION_CODE"] = "1000001"
            subprocess.check_call(build, env=env)
            self.assertEqual(snapshot.read_bytes(), b"0.9.32\n1000001\n")
            self.assertEqual(version.read_text(), "0.9.30\n44\n")
            apk = root / "package.apk"
            apk.write_bytes(b"apk")
            manifest = root / "android-update.json"
            subprocess.check_call([sys.executable, ROOT / "android/create-update-manifest.py",
                                   "--apk", apk, "--version-file", snapshot, "--output", manifest])
            data = json.loads(manifest.read_bytes())
            self.assertEqual((data["version_name"], data["version_code"]), ("0.9.32", 1000001))

    def test_commit_retry_and_partial_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            def git(*args):
                return subprocess.check_output(['git', '-C', directory, *args], text=True).strip()
            git('init', '-q')
            git('config', 'user.name', 'Version test')
            git('config', 'user.email', 'test@example.invalid')
            (root / 'android').mkdir()
            shutil.copy(ROOT / 'android/update-version.py', root / 'android/update-version.py')
            shutil.copytree(ROOT / '.githooks', root / '.githooks')
            (root / 'android/PORT_VERSION').write_text('0.9.29\n43\n')
            git('add', '.')
            git('commit', '-qm', 'baseline')
            git('config', 'core.hooksPath', '.githooks')
            (root / 'feature').write_text('staged\n')
            git('add', 'feature')
            (root / 'feature').write_text('unstaged\n')
            # An aborted commit/retry must derive the same version from HEAD.
            hook = str(root / '.githooks/pre-commit')
            subprocess.check_call([shell_executable(), hook], cwd=root)
            subprocess.check_call([shell_executable(), hook], cwd=root)
            self.assertEqual((root / 'android/PORT_VERSION').read_text(), '0.9.30\n44\n')
            git('commit', '-qm', 'feature')
            self.assertEqual(git('show', 'HEAD:android/PORT_VERSION'), '0.9.30\n44')
            self.assertEqual(git('show', 'HEAD:feature'), 'staged')
            self.assertEqual((root / 'feature').read_text(), 'unstaged\n')
            git('add', 'feature')
            git('commit', '-qm', 'second change')
            self.assertEqual(git('show', 'HEAD:android/PORT_VERSION'), '0.9.31\n45')
            subprocess.check_call([sys.executable, str(root / 'android/update-version.py'), '--check'])


if __name__ == '__main__':
    unittest.main()
