"""Policy introspection stays lazy when optional adapter files are omitted."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

POLICY = Path(__file__).resolve().parents[5] / "alphaapollo/domains/robotics/policy"
FAMILIES = {
    "robodojo_openpi": (
        "ROBODOJO_OWNED_IMPLEMENTATION",
        "ROBODOJO_POLICY_CONFIG",
        "ROBODOJO_SHARED_IMPLEMENTATION",
        "RoboDojoOpenPIAdapter",
        "connect_robodojo_policy",
    ),
    "vlabench_openpi": (
        "VLABENCH_OPENPI_ADAPTER_IDENTITY",
        "VLABenchOpenPIAdapter",
    ),
    "libero_openpi": (
        "LIBERO_OPENPI_ADAPTER_IDENTITY",
        "LiberoOpenPIAdapter",
        "LiberoOpenPIAdapterError",
        "LiberoOpenPIAdapterIdentity",
        "LiberoOpenPICompatibilityError",
        "LiberoOpenPIEvidenceError",
        "LiberoOpenPIProtocolError",
    ),
    "robocasa_openpi": (
        "ROBOCASA_OPENPI_ADAPTER_IDENTITY",
        "RoboCasaOpenPIAdapter",
        "RoboCasaOpenPIAdapterError",
        "RoboCasaOpenPIAdapterIdentity",
        "RoboCasaOpenPICompatibilityError",
        "RoboCasaOpenPIEvidenceError",
        "RoboCasaOpenPIProtocolError",
    ),
}


@pytest.mark.parametrize(
    "modules",
    [tuple(FAMILIES), ("robodojo_openpi",), ("libero_openpi",), (), None],
    ids=["complete", "robodojo-only", "partial", "empty", "package-absent"],
)
def test_policy_exports_inspect_files_without_importing_adapters(tmp_path, modules):
    package = tmp_path
    for name in ("alphaapollo", "domains", "robotics", "policy"):
        package /= name
        package.mkdir()
        (package / "__init__.py").write_text("")
    shutil.copyfile(POLICY / "__init__.py", package / "__init__.py")
    if modules is not None:
        adapters = package / "adapters"
        adapters.mkdir()
        shutil.copyfile(POLICY / "adapters/__init__.py", adapters / "__init__.py")
        for module in modules:
            (adapters / f"{module}.py").write_text(
                "\n".join(f"{name} = object()" for name in FAMILIES[module]) + "\n"
            )
    expected = [name for module in modules or () for name in FAMILIES[module]]
    all_adapters = [name for names in FAMILIES.values() for name in names]
    code = """
import importlib.abc, json, sys
sys.path.insert(0, sys.argv[1])
expected, all_adapters, has_package = json.loads(sys.argv[2])
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('alphaapollo.domains.robotics.policy.adapters'):
            raise AssertionError('introspection imported an adapter: ' + fullname)
guard = RejectOptional()
sys.meta_path.insert(0, guard)
import alphaapollo.domains.robotics.policy as policy
core = {'OpenPIClientPolicy', 'PublicVLAAdapter', 'VLAPolicy', 'VLAResult'}
assert set(policy.__all__) == core | set(expected)
assert set(policy.__all__) <= set(dir(policy))
assert not (set(all_adapters) - set(expected)) & set(dir(policy))
assert not any(name.startswith('alphaapollo.domains.robotics.policy.adapters')
               for name in sys.modules)
sys.meta_path.remove(guard)
if has_package:
    from alphaapollo.domains.robotics.policy import adapters
    assert set(adapters.__all__) == set(expected)
    for name in expected:
        assert getattr(policy, name) is getattr(adapters, name)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            code,
            str(tmp_path),
            json.dumps([expected, all_adapters, modules is not None]),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
