"""New user, mount, network, IPC, UTS and PID namespaces per team."""

import contextlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import tomllib

from bench import ASSETS, ROOT, STATE, sandbox

MODEL = "kimi-code/k3.2-flash"
HOME = Path(os.environ.get("KIMI_CODE_HOME", Path.home() / ".kimi-code")).resolve()


def init_home(path):
    path.mkdir(mode=0o700)
    # Only the managed Kimi provider and the requested Flash model. No skills or plugins.
    raw = (HOME / "config.toml").read_text()
    parsed = tomllib.loads(raw)
    provider = parsed["providers"]["managed:kimi-code"]
    if provider["api_key"] or provider["base_url"] != "https://api.kimi.com/coding/v1":
        raise RuntimeError("Expected managed Kimi login")
    sections = raw.split("\n[")
    text = 'default_model = "' + MODEL + '"\n'
    for s in sections[1:]:
        if s.startswith(('providers."managed:kimi-code"', 'models."' + MODEL + '"')):
            text += "\n[" + s
    text += '\n[thinking]\nenabled = true\neffort = "high"\n'
    (path / "config.toml").write_text(text)
    for name in ("region", "device_id"):
        if (HOME / name).exists():
            shutil.copyfile(HOME / name, path / name)
    (path / "credentials").mkdir()
    if len(list((HOME / "credentials").glob("*.json"))) != 1:
        raise RuntimeError("Unexpected credential directory, restrict mount first")


@contextlib.contextmanager
def relays(bridge):
    # End-to-end TLS, no forwarding to arbitrary destinations or host loopback.
    procs = []
    try:
        for i, host in enumerate(
            ["api.kimi.com", "auth.kimi.com", "api.kimi.ai", "auth.kimi.ai"], 2
        ):
            endpoint = bridge / ("tls" + str(i))
            p = subprocess.Popen(
                [
                    "socat",
                    "UNIX-LISTEN:" + str(endpoint) + ",fork,mode=0600",
                    "TCP4:" + host + ":443,connect-timeout=10",
                ],
                start_new_session=True,
            )
            procs.append(p)
            for _ in range(100):
                if endpoint.exists():
                    break
                if p.poll() != None:
                    raise RuntimeError("socat not available")
                time.sleep(0.01)
        yield
    finally:
        for p in procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, 15)
            p.wait()


def agent_cmd(run, bridge, seconds, workers, argv):
    # uid 0 is mapped to the caller inside an unprivileged namespace. Only low-port binding is enabled.
    cmd = sandbox() + [
        "--uid",
        "0",
        "--gid",
        "0",
        "--cap-add",
        "CAP_NET_BIND_SERVICE",
        "--hostname",
        "workstation",
        "--ro-bind",
        "/etc/ssl/certs",
        "/etc/ssl/certs",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--ro-bind",
        "/etc/nsswitch.conf",
        "/etc/nsswitch.conf",
        "--ro-bind",
        str(ROOT / "kit/hosts"),
        "/etc/hosts",
        "--ro-bind",
        str(ROOT / "kit"),
        "/kit",
        "--ro-bind",
        str(ASSETS / "kimi"),
        "/cli",
        "--ro-bind",
        str(ASSETS / "source"),
        "/source",
        "--ro-bind",
        str(bridge),
        "/bridge",
        "--dir",
        "/empty",
        "--dir",
        "/sandbox",
        "--bind",
        str(run / "home"),
        "/sandbox/.kimi-code",
        "--bind",
        str(HOME / "credentials"),
        "/sandbox/.kimi-code/credentials",
        "--bind",
        str(run / "work"),
        "/work",
        "--chdir",
        "/work",
    ]
    for k, v in {
        "HOME": "/sandbox",
        "USER": "worker",
        "SHELL": "/bin/bash",
        "PATH": "/kit:/cli:/usr/bin:/bin",
        "KIMI_CODE_HOME": "/sandbox/.kimi-code",
        "KIMI_CODE_SWARM": "1",
        "KIMI_DISABLE_TELEMETRY": "1",
        "KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY": str(workers),
        "KIMI_CODE_SWARM_TIMEOUT_MS": str(1000 * seconds),
        "KIMI_CODE_DISABLE_AUTO_UPDATE": "1",
        "TERM": "dumb",
        "NO_COLOR": "1",
    }.items():
        cmd += ["--setenv", k, v]
    return cmd + ["/kit/start"] + argv


def probe():
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        run = Path(tmp)
        bridge = run / "bridge"
        bridge.mkdir()
        (run / "work").mkdir()
        init_home(run / "home")
        with relays(bridge):
            subprocess.run(
                agent_cmd(
                    run,
                    bridge,
                    90,
                    2,
                    [
                        "/bin/bash",
                        "-ec",
                        """
            test ! -e /home
            test ! -e /dev/kfd
            test ! -e /runs
            test ! -e /state
            test ! -e /sandbox/.kimi-code/sessions
            test ! -e /proc/1/root/home
            test -x /kit/bench
            test -r /source/src/models/lfm3.cpp
            echo test >/work/write-test
            kimi --version
            kimi doctor
            getent hosts api.kimi.com
            curl --silent --show-error --max-time 10 -o /dev/null -w 'Kimi TLS HTTP %{http_code}\\n' https://api.kimi.com/coding/v1/models
            ip route
            """,
                    ],
                ),
                check=True,
                timeout=30,
            )


if __name__ == "__main__":
    probe()
