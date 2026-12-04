import io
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

    def test_llama_refuses_dynamic_cxx_runtime(self):
        needs = VERSION_INFO + '  0x0030:   Name: CXXABI_1.3  Flags: none  Version: 5\n'
        dynamic = ' 0x1 (NEEDED) Shared library: [libvulkan.so.1]\n'
        binary = Path('ck-synapse-worker-llama')
        with patch.object(check_linux_elf, 'readelf', side_effect=[VERSION_INFO, dynamic]), redirect_stdout(io.StringIO()):
            check_linux_elf.check(binary)
        dynamic += ' 0x1 (NEEDED) Shared library: [libstdc++.so.6]\n'
        with patch.object(check_linux_elf, 'readelf', side_effect=[needs, dynamic]), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, r'loads libstdc\+\+\.so\.6; needs CXXABI_1\.3'):
                check_linux_elf.check(binary)

    def test_cuda_accepts_vendor_runtime_but_not_direct_cxx_runtime(self):
        binary = Path('ck-synapse-worker-cuda')
        dynamic = ' 0x1 (NEEDED) Shared library: [libcudart.so.13]\n'
        with patch.object(check_linux_elf, 'readelf', side_effect=[VERSION_INFO, dynamic]), redirect_stdout(io.StringIO()):
            check_linux_elf.check(binary)
        dynamic += ' 0x1 (NEEDED) Shared library: [libstdc++.so.6]\n'
        with patch.object(check_linux_elf, 'readelf', side_effect=[VERSION_INFO, dynamic]), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, r'loads libstdc\+\+\.so\.6'):
                check_linux_elf.check(binary)

    def test_command_fails_when_readelf_fails(self):
        failure = subprocess.CalledProcessError(1, ['readelf'])
        with patch('sys.argv', ['check_linux_elf.py', 'ck-synapse']), redirect_stderr(io.StringIO()):
            with patch.object(subprocess, 'check_output', side_effect=failure) as call:
                with self.assertRaises(SystemExit) as error:
                    check_linux_elf.main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(call.call_args.args[0], ['readelf', '--wide', '--version-info', '--', 'ck-synapse'])
