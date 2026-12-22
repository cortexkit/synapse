import io
import re
import subprocess
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import check_linux_elf


VERSION_INFO = """
Version definition section '.gnu.version_d' contains 1 entry:
  000000: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: GLIBC_2.39

Version needs section '.gnu.version_r' contains 1 entry:
  000000: Version: 1  File: libc.so.6  Cnt: 2
  0x0010:   Name: GLIBC_2.9  Flags: none  Version: 3
  0x0020:   Name: GLIBC_2.28  Flags: WEAK  Version: 4
"""


class LinuxElfTests(unittest.TestCase):
    def test_refuses_weak_glibc_2_29_need(self):
        binary = Path('ck-synapse')
        output = io.StringIO()
        with patch.object(check_linux_elf, 'readelf', return_value=VERSION_INFO), redirect_stdout(output):
            check_linux_elf.check(binary)
        self.assertIn('highest glibc need is GLIBC_2.28', output.getvalue())
        above_floor = VERSION_INFO.replace('GLIBC_2.28', 'GLIBC_2.29')
        with patch.object(check_linux_elf, 'readelf', return_value=above_floor), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, r'needs GLIBC_2\.29, above GLIBC_2\.28'):
                check_linux_elf.check(binary)

    def check(self, name, libraries, version_info=VERSION_INFO):
        dynamic = ''.join(f' 0x1 (NEEDED) Shared library: [{library}]\n' for library in libraries)
        with patch.object(check_linux_elf, 'readelf', side_effect=[version_info, dynamic]), redirect_stdout(io.StringIO()):
            check_linux_elf.check(Path(name))

    def test_every_program_may_need_only_the_base_system(self):
        base = ['libgcc_s.so.1', 'libm.so.6', 'libc.so.6', 'ld-linux-aarch64.so.1']
        for name in ('ck-synapse', 'ck-synapse-worker-llama', 'ck-synapse-worker-cuda', 'ck-synapse-worker-vulkan'):
            with self.subTest(name=name):
                self.check(name, base)
                for library in ('libvulkan.so.1', 'libcudart.so.13', 'libcublasLt.so.13', 'libcuda.so.1', 'libstdc++.so.6'):
                    with self.assertRaisesRegex(ValueError, f'needs {re.escape(library)} to start'):
                        self.check(name, base + [library])

    def test_refuses_cxx_runtime_versions(self):
        needs = VERSION_INFO + '  0x0030:   Name: CXXABI_1.3  Flags: none  Version: 5\n'
        with self.assertRaisesRegex(ValueError, r'needs CXXABI_1\.3'):
            self.check('ck-synapse-worker-llama', ['libc.so.6'], needs)

    def test_command_fails_when_readelf_fails(self):
        failure = subprocess.CalledProcessError(1, ['readelf'])
        with patch('sys.argv', ['check_linux_elf.py', 'ck-synapse']), redirect_stderr(io.StringIO()):
            with patch.object(subprocess, 'check_output', side_effect=failure) as call:
                with self.assertRaises(SystemExit) as error:
                    check_linux_elf.main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(call.call_args.args[0], ['readelf', '--wide', '--version-info', '--', 'ck-synapse'])
