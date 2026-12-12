"""Check launch commands and the standalone Starling source bundle."""

import csv
import hashlib
import io
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def run(command, **kwargs):
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, **kwargs)


class LaunchTests(unittest.TestCase):
    def launch(self, *args, **overrides):
        env = os.environ.copy()
        for key in ('MPI_SOLVER', 'MPI_MAP_BY', 'MPI_HOSTFILE', 'MPI_REPORT_BINDINGS',
                    'WAVE_POLUS_UCX_RC', 'WAVE_MPI_BIN_DIR'):
            env.pop(key, None)
        env.update(MPIEXEC='/path with spaces/mpirun', WAVE_MPI_BIN_DIR='/frozen/bin')
        env.update(overrides)
        return run(['bash', 'run.sh', *args, '--dry-run'], env=env)

    def test_explicit_unequal_lengths(self):
        launch = self.launch('hybrid', '--ranks', '2', '--length', 'pi',
                             '--lx', '1', '--ly', '1.3', '--lz', '2',
                             '--time', '0.05', '--steps', '5', '--dims', '1x2x1',
                             '--verify', '--timings')
        self.assertEqual(launch.returncode, 0, launch.stderr)
        words = shlex.split(launch.stdout)
        self.assertEqual(words[:9], ['/path with spaces/mpirun', '-np', '2',
                                     '--nooversubscribe', '--map-by', 'slot:PE=4',
                                     '--bind-to', 'core', '/frozen/bin/wave_solver_mpi'])
        for key, value in {'--lx': '1', '--ly': '1.3', '--lz': '2', '--threads': '4',
                           '--time': '0.05', '--steps': '5', '--dims': '1x2x1'}.items():
            self.assertEqual(words.count(key), 1)
            self.assertEqual(words[words.index(key) + 1], value)
        self.assertIn('--verify', words)
        self.assertIn('--timings', words)
        self.assertNotIn('--length', words)
        self.assertNotIn('--cfl', words)

    def test_pure_mpi_shorthand_and_hostfile(self):
        launch = self.launch('mpi', '--ly', '1.3', '--length', 'pi',
                             MPI_HOSTFILE='/path with spaces/hosts')
        self.assertEqual(launch.returncode, 0, launch.stderr)
        words = shlex.split(launch.stdout)
        self.assertIn('/frozen/bin/wave_solver_mpi_pure', words)
        self.assertEqual(words[words.index('--hostfile') + 1], '/path with spaces/hosts')
        for key, value in {'--lx': '3.1415926535897931', '--ly': '1.3',
                           '--lz': '3.1415926535897931', '--threads': '1'}.items():
            self.assertEqual(words.count(key), 1)
            self.assertEqual(words[words.index(key) + 1], value)

    def test_bad_wrapper_arguments(self):
        cases = (
            (('--ranks', '2', '--ranks', '3'), 'duplicate option: --ranks'),
            (('--threads', '1', '--threads', '2'), 'duplicate option: --threads'),
            (('--length', '1', '--length', 'pi'), 'duplicate option: --length'),
            (('--lx', '1', '--lx', '2'), 'duplicate option: --lx'),
            (('--n', '8', '--n', '9'), 'duplicate option: --n'),
            (('--timings', '--timings'), 'duplicate option: --timings'),
            (('--dry-run',), 'duplicate option: --dry-run'),
            (('--ly',), 'missing value for --ly'),
            (('--time', '--steps', '2'), 'missing value for --time'),
            (('--time', '0.05', '--cfl', '0.5'), 'use either --time or --cfl'),
        )
        for args, message in cases:
            with self.subTest(args=args):
                result = self.launch('hybrid', *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, '')

    def test_polus_campaign_matrix(self):
        plan = run(['bash', 'scripts/polus/mpi_benchmark.sh', '--plan'])
        self.assertEqual(plan.returncode, 0, plan.stderr)
        rows = list(csv.DictReader(io.StringIO(plan.stdout)))
        self.assertEqual(len(rows), 54)
        self.assertIn({'mode': 'mpi', 'n': '128', 'length': 'pi', 'ranks': '32',
                       'threads': '1', 'slots': '32', 'placement': 'two_nodes'}, rows)
        self.assertIn({'mode': 'hybrid', 'n': '512', 'length': '1', 'ranks': '4',
                       'threads': '4', 'slots': '16', 'placement': 'single'}, rows)


class StageTests(unittest.TestCase):
    def test_starling_bundle_builds(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary) / 'starling'
            staged = run(['bash', 'starling-workflow/stage.sh', str(stage)])
            self.assertEqual(staged.returncode, 0, staged.stderr)
            for line in (stage / 'sources.sha256').read_text().splitlines():
                digest, relative = line.split(maxsplit=1)
                self.assertEqual(hashlib.sha256((stage / relative).read_bytes()).hexdigest(),
                                 digest)
            for relative in ('job.sh', 'rank.py', 'collect.py', 'layouts/r1-t1.csv'):
                self.assertTrue((stage / relative).is_file(), relative)
            built = run([os.environ.get('MAKE', 'make'), '-C', str(stage),
                         'BUILD_DIR=build', 'serial', 'mpi-pure', 'hybrid'])
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            for binary in ('wave_solver_serial', 'wave_solver_mpi_pure', 'wave_solver_mpi'):
                self.assertTrue((stage / 'build' / binary).is_file(), binary)


if __name__ == '__main__':
    unittest.main()
