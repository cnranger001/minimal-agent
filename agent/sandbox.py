"""The only execution boundary for both generated Python and document renderers."""

import subprocess
import time
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4

IMAGE = "minimal-agent-artifacts:1"
MAX_LOG = 12_000


def _log(stream):
    stream.seek(0)
    data = stream.read(MAX_LOG + 1)
    return data[:MAX_LOG].decode("utf8", "replace") + ("\n… truncated" if len(data) > MAX_LOG else "")


def execute(code: str, inputs: Path, output: Path, *, render="", check=lambda: None, timeout=90):
    """Map just two folders. Both data and program text stay out of the command line."""
    name = "minimal-" + uuid4().hex
    source, target = ("output", "preview") if render else ("input", "output")
    inputs.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(0o777)  # A fresh, otherwise empty mount for the unprivileged container user.
    args = [
        "docker", "run", "--rm", "-i", "--pull=never", "--name", name, "--network=none",
        "--read-only", "--user=10001:10001", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--cpus=2", "--pids-limit=192", "--memory=1536m", "--memory-swap=1536m",
        "--shm-size=192m", "--tmpfs=/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "--ulimit=fsize=67108864:67108864", "--log-driver=none",
        "--mount", f"type=bind,source={inputs.resolve()},target=/workspace/{source},readonly",
        "--mount", f"type=bind,source={output.resolve()},target=/workspace/{target}",
        IMAGE, "-", *([render] if render else []),
    ]
    check()
    with TemporaryFile() as stdin, TemporaryFile() as stdout, TemporaryFile() as stderr:
        stdin.write(code.encode())
        stdin.seek(0)
        start = time.monotonic()
        try:
            process = subprocess.Popen(args, stdin=stdin, stdout=stdout, stderr=stderr)
        except FileNotFoundError:
            raise ValueError("Install Docker Desktop and build minimal-agent-artifacts:1 first.") from None
        try:
            while process.poll() is None:
                check()
                if time.monotonic() - start > timeout:
                    raise TimeoutError(f"Stopped the sandbox after {timeout} seconds.")
                if stdout.tell() + stderr.tell() > 2_000_000:
                    raise ValueError("The script generated too much log output.")
                time.sleep(.15)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
            output.chmod(0o755)  # A subsequent container needs read access for rendering.
        result = dict(exit_code=process.returncode, stdout=_log(stdout), stderr=_log(stderr))
        if process.returncode == 125:
            result["error"] = "Start Docker Desktop and build minimal-agent-artifacts:1. Host execution is disabled."
        return result
