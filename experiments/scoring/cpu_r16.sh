#!/bin/bash
# Full CPU suite, then the mutation sweep, on the working tree.
L=/work/pixeltair_runs/logs; PY=/envs/scalesr/bin/python
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/work/pixeltair_runs/tmp CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
cd /work/ScaleSR
$PY tests/pixeltair/run_cpu.py > $L/cpu_suite_r16.log 2>&1; echo "CPU_SUITE_R16_EXIT $?" >> $L/cpu_suite_r16.log
$PY tests/pixeltair/mutations.py --jobs 12 --threads 4 > $L/mutations_r16.log 2>&1; echo "MUTATIONS_R16_EXIT $?" >> $L/mutations_r16.log
