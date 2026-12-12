"""Reproduce everything with one command: python run_all.py  (Python 3.12 or newer)

Creates .venv, installs the pinned requirements.txt, then runs every script in order."""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, '.venv', 'Scripts' if os.name == 'nt' else 'bin', 'python.exe' if os.name == 'nt' else 'python')
STEPS = ['parse_reports', 'train_eval', 'export_models', 'extra_checks', 'verification', 'extra_experiments', 'analytical_checks', 'fig_physics', 'fig_ml']


def main():
    if sys.version_info < (3, 12):
        sys.exit(f'Python 3.12+ needed for the pinned libraries (this is {sys.version.split()[0]}). On Windows try: py -3.13 run_all.py')
    if not os.path.exists(PY):
        subprocess.run([sys.executable, '-m', 'venv', os.path.join(ROOT, '.venv')], check=True)
    subprocess.run([PY, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '-r', os.path.join(ROOT, 'requirements.txt')], check=True)
    for s in STEPS:
        if s == 'analytical_checks' and not os.environ.get('TEMPSENTINEL_MODEL_PARAMS', '').strip():
            print('===== src/analytical_checks.py SKIPPED: TEMPSENTINEL_MODEL_PARAMS is not set (private model file) =====', flush=True)
            continue
        print(f'\n===== src/{s}.py =====', flush=True)
        t = time.time()
        subprocess.run([PY, os.path.join(ROOT, 'src', s + '.py')], check=True, cwd=ROOT, env={**os.environ, 'PYTHONUTF8': '1'})
        print(f'({time.time() - t:.0f} s)', flush=True)
    print('\nAll done: see figures/, results/ and results/tables/.')


if __name__ == '__main__':
    main()
