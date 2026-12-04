"""Check the Linux candidate's glibc floor and GPU workers' C++ linkage."""

import argparse
import os
import re
import subprocess
from pathlib import Path


GLIBC_FLOOR = (2, 28)
LLAMA_LIBRARIES = {
    'libc.so.6', 'libm.so.6', 'libpthread.so.0', 'libdl.so.2', 'librt.so.1',
    'libgcc_s.so.1', 'ld-linux-x86-64.so.2', 'ld-linux-aarch64.so.1',
    'libvulkan.so.1',
}


def readelf(binary, option):
    return subprocess.check_output(
        ['readelf', '--wide', option, '--', str(binary)],
        env=dict(os.environ, LC_ALL='C'), text=True,
    )


def check(binary):
    # Version needs put Name before Flags, including weak needs. Version
    # definitions describe exports and put Flags before Name instead.
    needs = re.findall(r'^\s*0x[0-9a-f]+:\s+Name: (\S+)\s+Flags:',
                       readelf(binary, '--version-info'), re.M)
    versions: dict[str, tuple[int, ...]] = {}
    problems = []
    for name in needs:
        if name.startswith('GLIBC_'):
            version = name.removeprefix('GLIBC_')
            if re.fullmatch(r'[0-9]+(?:\.[0-9]+)+', version):
                versions[name] = tuple(map(int, version.split('.')))
            else:
                problems.append(f'needs {name}, outside the GLIBC_2.28 ABI')
    if versions:
        highest = max(versions, key=versions.__getitem__)
        if versions[highest] > GLIBC_FLOOR:
            problems.append(f'needs {highest}, above GLIBC_2.28')
        print(f'{binary}: highest glibc need is {highest}')
    else:
        print(f'{binary}: no numeric glibc needs')

    if binary.name in ('ck-synapse-worker-llama', 'ck-synapse-worker-cuda'):
        libraries = re.findall(r'\(NEEDED\)\s+Shared library: \[([^\]]+)\]',
                               readelf(binary, '--dynamic'))
        print(f'{binary}: DT_NEEDED: {", ".join(libraries)}')
        if binary.name == 'ck-synapse-worker-llama':
            problems += [f'loads {name}' for name in libraries if name not in LLAMA_LIBRARIES]
        else:
            # Check the worker's direct C++ dependency; NVIDIA's separate
            # libcudart still relies on the host's GNU C++ runtime.
            problems += [f'loads {name}' for name in libraries
                         if name.startswith(('libstdc++.', 'libc++.', 'libc++abi.'))]
        problems += [f'needs {name}' for name in needs if name.startswith(('GLIBCXX_', 'CXXABI_'))]

    if problems:
        raise ValueError(f'{binary}: {"; ".join(sorted(set(problems)))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    args = parser.parse_args()
    try:
        check(args.binary)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'Linux release ELF check: {error}\n')


if __name__ == '__main__':
    main()
