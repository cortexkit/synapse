"""Exercise the packaged module and workers, including refusal exit codes."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def run(binary, arg, code, token, env=None, options=()):
    p = subprocess.run([str(binary), arg, *options], capture_output=True, text=True, env=env)
    output = p.stdout + p.stderr
    print(output)
    if p.returncode != code or token not in output:
        raise ValueError(f'{binary.name}: expected {code}/{token}, got {p.returncode}/{output}')
    return output


def check_domain(binary):
    p = subprocess.run([str(binary), '--ck-domain'], capture_output=True, text=True, timeout=2)
    headline = 'Local AI Engine: models, Neural Engine pause and status'
    if p.returncode != 0 or p.stdout.splitlines() != [headline] or p.stderr:
        raise ValueError(f'{binary.name}: invalid --ck-domain response: {p.returncode}/{p.stdout!r}/{p.stderr!r}')
    print(p.stdout, end='')


def check_source(binary, commit):
    # Hardware records don't name the shipped programs, so this is what ties a
    # package to the commit being released.
    p = subprocess.run([str(binary), 'certify', 'source'], capture_output=True, text=True)
    if p.returncode != 0 or p.stdout.strip() != commit:
        raise ValueError(f'{binary.name}: built from {p.stdout.strip() or p.stderr!r}, expected {commit}')


def main(root, commit):
    os_arch = root.name
    windows = os_arch.startswith('windows-')
    suffix = '.exe' if windows else ''
    if Path.cwd().resolve().is_relative_to(root):
        raise ValueError('release smoke must run outside the asset directory')
    if os_arch.startswith('linux-'):
        # Users start the programs without this; every program must too.
        os.environ.pop('LD_LIBRARY_PATH', None)
    module = root / ('ck-synapse' + suffix)
    check_domain(module)
    check_source(module, commit)
    run(module, '--version', 0, 'ck-synapse ')
    run(root / ('ck-synapse-worker-llama' + suffix), '--version', 0, 'ck-synapse-worker-llama ')
    if os_arch == 'darwin-arm64':
        run(root / 'ck-synapse-worker-ane-direct', '--version', 0, 'ane')
        return
    cuda_shipped = os_arch != 'windows-arm64'
    for feature in ('cuda', 'vulkan') if cuda_shipped else ('vulkan',):
        binary = root / ('ck-synapse-worker-' + feature + suffix)
        output = run(binary, '--version', 0, feature)
        if not re.search(r'\bfeatures=' + feature + r'\b', output):
            raise ValueError('worker feature disabled')
        if not re.search(r'\bmanifest_digest=[0-9a-f]{64}\b', output):
            raise ValueError('missing embedded manifest digest')
    cuda = root / ('ck-synapse-worker-cuda' + suffix)
    if cuda_shipped:
        run(cuda, '--probe-floor', 2, 'cuda_no_driver')
    if cuda_shipped:
        with tempfile.TemporaryDirectory() as empty:
            alone = Path(empty) / cuda.name
            alone.write_bytes(cuda.read_bytes())
            alone.chmod(0o755)
            missing = 'cublasLt64_13.dll' if windows else 'libcublasLt.so.13'
            run(alone, '--probe-libraries', 2, 'cuda_runtime_missing:' + missing)
        run(cuda, '--probe-libraries', 0, '"status":"ok"')
    vulkan = root / ('ck-synapse-worker-vulkan' + suffix)
    with tempfile.TemporaryDirectory() as empty:
        env = dict(os.environ, VK_DRIVER_FILES=empty)
        run(vulkan, '--probe-floor', 2, 'vulkan_no_device', env)
        # A machine without drivers can now still use the processor for search.
        report = json.loads(run(module, '--check-backend', 0, '"backends"', env, options=('--json',)))
        rows = {row['backend']: row for row in report['backends']}
        if report['usable'] is not True or [name for name, row in rows.items() if row['runnable']] != ['cpu']:
            raise ValueError('expected only the processor backend to be runnable')
        # Also where the CUDA worker isn't shipped: no release runner has NVIDIA's driver.
        for backend in ('vulkan', 'cuda'):
            if rows.get(backend, {}).get('reason') != 'driver_missing':
                raise ValueError(f'expected {backend} refusal: driver_missing')
    if not windows:
        lavapipe = list(Path('/usr/share/vulkan/icd.d').glob('lvp*.json'))
        if len(lavapipe) != 1:
            raise ValueError('expected exactly one Mesa lavapipe ICD')
        run(vulkan, '--probe-floor', 2, 'vulkan_software_device', dict(os.environ, VK_DRIVER_FILES=str(lavapipe[0])))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
