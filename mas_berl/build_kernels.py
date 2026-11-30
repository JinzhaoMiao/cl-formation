"""Build both Scheme 1 forecast kernels with the same C99 compiler and flags."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang') or shutil.which('gcc'))
    args = parser.parse_args()
    if not args.cc:
        parser.error('Specify a Clang or GCC executable with --cc.')
    folder = Path(__file__).resolve().parent
    suffix = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    flags = ['-O2', '-std=c99', '-ffp-contract=off', '-dynamiclib' if sys.platform == 'darwin' else '-shared']
    if os.name != 'nt':
        flags.append('-fPIC')
    target_triple = subprocess.check_output([args.cc, '-dumpmachine'], text=True).strip().lower()
    math_libraries = [] if 'msvc' in target_triple else ['-lm']
    with TemporaryDirectory(dir=folder) as scratch:
        for source, target in [('prediction_rk4', '_prediction_rk4'), ('ddr_forecast', 'ddr_forecast')]:
            result = Path(scratch) / (target + suffix)
            subprocess.run([args.cc, *flags, str(folder / (source + '.c')), '-o', str(result), *math_libraries], check=True)
        for result in Path(scratch).glob('*' + suffix):
            result.replace(folder / result.name)
    print('Built proposed and DDR-MPC forecast kernels.')


if __name__ == '__main__':
    main()
