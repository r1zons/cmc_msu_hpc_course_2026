"""Check every reported GPU time layer against the discrete sine mode."""

import math
import subprocess
import sys


if len(sys.argv) < 2:
    sys.exit('usage: test_cuda_steps.py [LAUNCHER ...] SOLVER [ARGS ...]')
n = 8
lengths = (1.0, 1.3, 2.0)
dt = 0.01
frequency = math.pi * math.sqrt(sum(1 / length**2 for length in lengths))
theta = 2 * math.asin(dt * n * frequency / math.pi * math.sin(math.pi / (2 * n)))
for steps in (1, 5):
    command = [*sys.argv[1:], '--n', str(n), '--steps', str(steps),
               '--time', repr(dt * steps), '--verify-steps', '--timings']
    for axis, length in zip('xyz', lengths):
        command += ['--l' + axis, repr(length)]
    print('$', ' '.join(command), flush=True)
    output = subprocess.check_output(command, text=True)
    print(output, end='', flush=True)
    fields = dict(line.split('=', 1) for line in output.splitlines() if '=' in line)
    for step in range(1, steps + 1):
        error = float(fields[f'step_{step}_max_absolute_error'])
        expected = abs(math.cos(theta * step) - math.cos(frequency * dt * step))
        assert abs(error - expected) < 5e-14
    assert error == float(fields['max_absolute_error'])
    assert float(fields['step_verification_seconds']) > 0
    assert float(fields['solve_wall_seconds']) > 0
print('PASS GPU per-step verification')
