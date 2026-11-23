"""One isolated scoring process per lease; no provider credentials or network."""

from pathlib import Path


def command(root, attempt, gpu, assets, script="score_one.py", reference_cache=None):
    root, attempt = Path(root), Path(attempt)
    bwrap = assets.get("bwrap", "/usr/bin/bwrap")
    a = [bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
    for p in [
        "/usr",
        "/lib",
        "/lib64",
        "/bin",
        "/sbin",
        "/sys",
        "/etc/alternatives",
        "/etc/ld.so.cache",
    ]:
        a += ["--ro-bind", p, p]
    a += ["--proc", "/proc", "--dev", "/dev"]
    for p in (
        ["/dev/nvidia" + str(gpu["index"]), "/dev/nvidiactl", "/dev/nvidia-uvm"] if gpu else []
    ):
        a += ["--dev-bind", p, p]
    for src, dst in [
        (assets["python"], "/opt/python"),
        (assets["envlibs"], "/opt/env-libs"),
        (assets["modellibs"], "/opt/model-libs"),
        (assets["diana"], "/opt/diana"),
        (assets["core"], "/opt/core"),
        (assets["official"], "/opt/official"),
        (assets["dataset"], "/dataset"),
        (str(root / "runtime"), "/scripts"),
    ]:
        a += ["--ro-bind", src, dst]
    if reference_cache is not None:
        a += [
            "--bind" if script == "prepare_reference.py" else "--ro-bind",
            str(reference_cache),
            "/reference-cache",
        ]
    (attempt / "tmp").mkdir(exist_ok=True)
    a += [
        "--bind",
        str(attempt),
        "/output",
        "--bind",
        str(attempt / "tmp"),
        "/tmp",
        "--chdir",
        "/output",
        "--clearenv",
    ]
    env = {
        "PATH": "/opt/python/bin:/usr/bin:/bin",
        "PYTHONHOME": "/opt/python",
        "PYTHONPATH": "/opt/diana:/opt/core/src:/opt/env-libs:/opt/official:/opt/model-libs",
        "HOME": "/output/home",
        "TMPDIR": "/tmp",
        "XDG_CACHE_HOME": "/output/cache",
        "XDG_CONFIG_HOME": "/output/config",
        "XDG_DATA_HOME": "/output/share",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": gpu["uuid"] if gpu else "",
        "FLASHINFER_WORKSPACE_BASE": "/output/official-work",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MAX_JOBS": "2",
    }
    for k, v in env.items():
        a += ["--setenv", k, v]
    return a + ["/opt/python/bin/python3.11", "/scripts/" + script]
