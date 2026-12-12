"""Synthetic, local-only tests for MPI campaign preparation and analysis."""
import csv
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import mpi_campaign as mc


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'campaign'
        mc.prepare(self.root, 731)
        self.rows = mc.load_manifest(self.root / 'manifest.csv')
        self.records = []
        for r in self.rows:
            elapsed = (10 if r['ranks'] == '1' else 5) + int(r['repetition']) / 100
            self.records.append({
                'measurement_id': r['measurement_id'], 'status': 'passed', 'mode': r['mode'],
                'n': r['n'], 'length': r['length'], 'steps': r['steps'],
                'final_time': r['final_time'], 'ranks': r['ranks'], 'threads': r['threads'],
                'dims': r['dims'], 'solve_wall_seconds': str(elapsed),
                'expected_slots':r['expected_slots'],'expected_nodes':r['expected_nodes'],
                'actual_nodes':r['expected_nodes'],'actual_slots':r['expected_slots'],
                'hosts':','.join('node%d'%(i%int(r['expected_nodes'])) for i in range(int(r['ranks']))),
                'max_absolute_error': str(mc.expected_error(int(r['n']), float(r['length']), 20)),
                'boundary_check': 'passed'})
        self._write()

    def tearDown(self): self.tmp.cleanup()

    def _write(self):
        folder = self.root / 'measurements'
        for p in folder.glob('*.csv'): p.unlink()
        with (folder / 'records.csv').open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(self.records[0])); w.writeheader(); w.writerows(self.records)

    def _analyze(self):
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()): return mc.analyze(self.root)

    def test_manifest_exact_matrix_seed_and_topology(self):
        self.assertEqual(len(self.rows), 540)
        self.assertEqual(len({r['measurement_id'] for r in self.rows}), 540)
        self.assertEqual(Counter(r['mode'] for r in self.rows), {'mpi': 300, 'hybrid': 240})
        self.assertEqual(len({(r['mode'],r['n'],r['length'],r['ranks'],r['threads']) for r in self.rows if r['mode']=='mpi'}),30)
        self.assertEqual(len({(r['mode'],r['n'],r['length'],r['ranks'],r['threads']) for r in self.rows if r['mode']=='hybrid'}),24)
        self.assertEqual(Counter(r['repetition'] for r in self.rows), {str(i): 54 for i in range(1,11)})
        with (self.root/'submissions.csv').open(newline='') as f: states=list(csv.DictReader(f))
        self.assertEqual(len(states),540)
        self.assertEqual({r['state'] for r in states},{'pending'})
        self.assertEqual(mc.rows(731), mc.rows(731))
        self.assertNotEqual(mc.rows(731), mc.rows(732))
        expected={'mpi':{1:'1x1x1',4:'2x2x1',8:'2x2x2',16:'4x2x2',32:'4x4x2'},
                  'hybrid':{1:'1x1x1',2:'2x1x1',4:'2x2x1',8:'2x2x2'}}
        for r in self.rows:
            self.assertEqual(r['dims'], expected[r['mode']][int(r['ranks'])])
            self.assertEqual(int(r['expected_slots']), int(r['ranks'])*int(r['threads']))
            l=float(r['length']); n=int(r['n'])
            self.assertAlmostEqual(float(r['final_time']),10/(math.sqrt(3)*n/l),places=15)

    def test_complete_campaign_statistics_and_speedups(self):
        self.assertEqual(self._analyze(), 0)
        with (self.root/'analysis'/'summary.csv').open(newline='') as f: out=list(csv.DictReader(f))
        mpi=next(r for r in out if r['mode']=='mpi' and r['n']=='128' and r['length']=='1.0' and r['ranks']=='4')
        hyb=next(r for r in out if r['mode']=='hybrid' and r['n']=='128' and r['length']=='1.0' and r['ranks']=='2')
        self.assertAlmostEqual(float(mpi['speedup']),2.0,places=1)
        self.assertAlmostEqual(float(hyb['speedup']),2.0,places=1)
        self.assertEqual(mpi['valid_repetitions'],'10')
        self.assertGreater(float(mpi['sample_stddev']),0)
        self.assertLess(float(mpi['min_seconds']),float(mpi['median_seconds']))
        self.assertLess(float(mpi['median_seconds']),float(mpi['max_seconds']))
        self.assertGreater(float(mpi['coefficient_variation']),0)
        self.assertTrue((self.root/'analysis'/'validation.txt').read_text().startswith('campaign_status=complete'))

    def test_missing_reference_duplicate_malformed_wrong_error_and_incomplete(self):
        missing=[r for r in self.records if r['mode']=='mpi' and r['n']=='128' and r['length']=='1.0' and r['ranks']=='1']
        base=missing[0]
        self.records=[r for r in self.records if r not in missing]; self._write()
        self.assertEqual(self._analyze(),1)
        report=(self.root/'analysis'/'validation.txt').read_text()
        self.assertIn('missing valid one-rank reference', report)
        self.assertIn('missing measurement', report)
        with (self.root/'analysis'/'summary.csv').open(newline='') as f: summary=list(csv.DictReader(f))
        affected=next(r for r in summary if r['mode']=='mpi' and r['n']=='128' and r['length']=='1.0' and r['ranks']=='4')
        self.assertEqual(affected['speedup'],'')
        with (self.root/'measurements'/'duplicate.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(base)); w.writeheader(); w.writerow(base); w.writerow(base)
        self.assertEqual(self._analyze(),1)
        self.assertIn('duplicate measurement result', (self.root/'analysis'/'validation.txt').read_text())
        self.assertIn('valid=530', (self.root/'analysis'/'validation.txt').read_text())
        (self.root/'measurements'/'duplicate.csv').unlink()
        bad=self.records[0]; bad['solve_wall_seconds']='not-a-number'; bad['status']='failed'
        self.records[1]['max_absolute_error']='0.25'; self._write()
        self.assertEqual(self._analyze(),1)
        report=(self.root/'analysis'/'validation.txt').read_text()
        self.assertIn('failed execution',report)
        self.assertIn('incorrect numerical error',report)

    def test_preparation_refuses_existing_campaign(self):
        with self.assertRaises(FileExistsError): mc.prepare(self.root, 999)
        self.assertEqual(len(mc.load_manifest(self.root/'manifest.csv')),540)

    def test_invalid_manifest_topology_is_reported(self):
        path=self.root/'manifest.csv'
        with path.open(newline='') as f: rows=list(csv.DictReader(f)); fields=list(rows[0])
        row=next(r for r in rows if r['mode']=='mpi' and r['ranks']=='4')
        row['dims']='1x1x4'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
        self.assertEqual(self._analyze(),1)
        self.assertIn('invalid parameter combination', (self.root/'analysis'/'validation.txt').read_text())

    def test_submission_dry_run_does_not_call_bsub(self):
        import os, subprocess
        fake=Path(self.tmp.name)/'bin'; fake.mkdir()
        marker=Path(self.tmp.name)/'bsub-was-called'
        bsub=fake/'bsub'; bsub.write_text('#!/bin/sh\ntouch "$MARKER"\n'); bsub.chmod(0o755)
        env=dict(os.environ,PATH=str(fake)+os.pathsep+os.environ['PATH'],MARKER=str(marker))
        plan=subprocess.run([sys.executable,str(Path(mc.__file__).with_name('mpi_campaign_submit.py')),
            str(self.root),'--plan'],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        self.assertEqual(plan.returncode,0,plan.stderr)
        self.assertEqual(len(plan.stdout.splitlines()),540)
        ids = ['mpi-n128-l1-r%d-t1-rep01' % r for r in (1, 8, 16)]
        ids.append('hybrid-n128-l1-r1-t4-rep01')
        done=subprocess.run([sys.executable,str(Path(mc.__file__).with_name('mpi_campaign_submit.py')),
            str(self.root),'--submit-batch','--repetition','1','--ids',','.join(ids),
            '--max-jobs','4','--max-slots','32','--dry-run'],text=True,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        self.assertEqual(done.returncode,0,done.stderr)
        self.assertEqual(done.stdout.count('DRY-RUN bsub'),4)
        for measurement in ids:
            job = (self.root / 'jobs' / (measurement + '.lsf')).read_text()
            mode = measurement.split('-')[0]
            binary = 'wave_solver_mpi_pure' if mode == 'mpi' else 'wave_solver_mpi'
            self.assertIn(f'MPI_SOLVER="$CAMPAIGN/bin/{binary}"', job)
            for assignment in (f"MODE='{mode}'", "N='128'", "LENGTH='1.0'"):
                self.assertIn(assignment, job.split())
            command = ' '.join(job.replace('\\\n', ' ').split())
            self.assertIn('bash run.sh "$MODE" --ranks "$RANKS" --threads "$THREADS"', command)
            self.assertIn('--length "$LENGTH" --steps "$STEPS" --cfl "$CFL" --dims "$DIMS"', command)
        self.assertFalse(marker.exists())
        env['POLUS_SUBMISSION_HOST']='1'
        refused=subprocess.run([sys.executable,str(Path(mc.__file__).with_name('mpi_campaign_submit.py')),
            str(self.root),'--submit-one',ids[0],'--max-jobs','1','--max-slots','1'],
            text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
        self.assertNotEqual(refused.returncode,0)
        self.assertIn('binaries have not been frozen',refused.stderr)
        self.assertFalse(marker.exists())

    def test_record_files_are_not_overwritten_on_retry(self):
        import subprocess
        raw=self.root/'measurements'/'raw.stdout'
        raw.write_text('n=128\nlx=1\ntime_steps=20\nphysical_final_time=0.045\nmpi_ranks=1\nopenmp_threads=1\nprocess_grid=1x1x1\nboundary_check=passed\n')
        script=str(Path(mc.__file__).with_name('mpi_campaign_record.py'))
        def command(job):
            return [sys.executable,script,str(self.root),'sample',job,'node 1','mpi','128','1','20',
                    '0.045','1','1','1x1x1','1','1','short','start','finish',str(raw)]
        for job in ('123','124'):
            subprocess.run(command(job),check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        first=self.root/'measurements'/'sample.123.csv'; original=first.read_bytes()
        self.assertTrue((self.root/'measurements'/'sample.124.csv').exists())
        retry=subprocess.run(command('123'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.assertNotEqual(retry.returncode,0)
        self.assertEqual(first.read_bytes(),original)


if __name__=='__main__': unittest.main()
