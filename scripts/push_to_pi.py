#!/usr/bin/env python3
"""Send the Pi-side files from this PC to the Raspberry Pi, and verify them.

Why this exists: running a NEW script against OLD files on the Pi gives confusing
errors (for example "unrecognized arguments: --detect-only"). This tool sends every
file the camera runner needs in ONE ssh connection (so one password prompt), converts
them to Unix line endings, and checks a SHA-256 checksum of every file on the Pi.

Usage (project root, venv active, Pi reachable):
    python scripts/push_to_pi.py --host atharva_kelkar@raspberrypi.local
    python scripts/push_to_pi.py --host atharva_kelkar@192.168.29.198
    python scripts/push_to_pi.py --host atharva_kelkar@raspberrypi.local --dry-run

It prints PUSH_OK on the Pi only if every checksum matches. The project folder on the
Pi must already exist (default ~/cameo).
"""

import argparse
import hashlib
import io
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Everything the camera runner, the time-lapse tool and the launch scripts need.
PI_FILES = [
    "utils/captioning.py",
    "utils/cameras.py",
    "utils/llamacpp_backend.py",
    "utils/presence.py",
    "utils/video_pipeline.py",
    "utils/event_runner.py",
    "utils/timelapse.py",
    "scripts/pi/camera_events.py",
    "scripts/pi/timelapse.py",
    "scripts/pi/bench_detector.py",
    "scripts/pi/run_camera.sh",
    "scripts/pi/monitor.sh",
    "scripts/pi/setup_llamacpp.sh",
    "scripts/pi/run_pi.sh",
]
MANIFEST = ".push_manifest.sha256"


def read_for_pi(path):
    """File bytes as they should exist on the Pi: Unix line endings."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def build_archive(root, files):
    """Return (tar_bytes, manifest_text) for ``files`` relative to ``root``."""
    manifest_lines = []
    buffer = io.BytesIO()
    now = time.time()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in files:
            data = read_for_pi(Path(root) / name)
            info = tarfile.TarInfo(name=name)          # forward slashes, relative paths
            info.size = len(data)
            info.mtime = now
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(info, io.BytesIO(data))
            manifest_lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        manifest = ("\n".join(manifest_lines) + "\n").encode()
        info = tarfile.TarInfo(name=MANIFEST)
        info.size = len(manifest)
        info.mtime = now
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(manifest))
    return buffer.getvalue(), manifest.decode()


def quote_remote_dir(remote_dir):
    """Quote for the remote shell but keep a leading ~/ so it expands there."""
    if remote_dir == "~":
        return "~"
    if remote_dir.startswith("~/"):
        return "~/" + shlex.quote(remote_dir[2:])
    return shlex.quote(remote_dir)


def remote_command(remote_dir):
    return (
        f"cd {quote_remote_dir(remote_dir)} && tar xf - && "
        f"sha256sum -c {MANIFEST} && chmod +x scripts/pi/*.sh && echo PUSH_OK"
    )


def push(host, root=PROJECT_ROOT, files=PI_FILES, remote_dir="~/cameo",
         runner=subprocess.run, dry_run=False, out=print):
    missing = [name for name in files if not (Path(root) / name).exists()]
    if missing:
        out("Missing local files (are you in the project folder?): " + ", ".join(missing))
        return False
    archive, manifest = build_archive(root, files)
    command = remote_command(remote_dir)
    out(f"Sending {len(files)} files ({len(archive) / 1024:.0f} KB) to {host}:{remote_dir}")
    for name in files:
        out(f"  {name}")
    if dry_run:
        out(f"\n(dry run) would run:  ssh {host} \"{command}\"")
        return True
    out("\nConnecting (enter the Pi's password if asked) ...")
    result = runner(["ssh", host, command], input=archive)
    if result.returncode != 0:
        out("\nPush FAILED. Possible reasons: wrong password or host, the folder "
            f"{remote_dir} does not exist on the Pi, or a checksum did not match "
            "(see the lines above). Nothing is half-updated silently: re-run after fixing.")
        return False
    out(f"\nAll {len(files)} files were copied and their checksums verified on the Pi.\n"
        "Next, on the Pi:   cd ~/cameo && source venv/bin/activate && "
        "bash scripts/pi/run_camera.sh --detect-only")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="user@host, e.g. atharva_kelkar@raspberrypi.local")
    parser.add_argument("--remote-dir", default="~/cameo", help="project folder on the Pi")
    parser.add_argument("--dry-run", action="store_true", help="show what would be sent")
    args = parser.parse_args(argv)
    ok = push(args.host, remote_dir=args.remote_dir, dry_run=args.dry_run)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
