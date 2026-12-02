#!/bin/bash
#SBATCH --job-name=fraccionamiento
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --partition=multi
#SBATCH --time=0-06:00
#SBATCH --output=%x-%j.out
# Fractionated radiotherapy on tumorspheres.
# Uso: sbatch [--partition=..] [--time=..] frac.sh <suite> <realizations> <steps> <ps> <outdir>
set -eo pipefail
SUITE=$1; REAL=$2; STEPS=$3; PS=$4; OUT=$5
mkdir -p "$OUT"
. /etc/profile
set --
export PATH=$HOME/.miniconda/envs/tumorsphere2/bin:$PATH
# one BLAS thread per worker: the parallelism is over realizations
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE="$HOME/tumoresferas/fraccionamiento_2026-12/code"
echo "$(date +%F_%T) start host=$(hostname) suite=$SUITE real=$REAL steps=$STEPS ps=$PS cpus=$SLURM_CPUS_PER_TASK"
python3 -I "$CODE/experiments/fractionation_experiment.py" \
  --suite "$SUITE" --realizations "$REAL" --steps "$STEPS" --ps "$PS" \
  --processes "$SLURM_CPUS_PER_TASK" \
  --out "$OUT/frac_${SUITE}_t${STEPS}_ps${PS}.csv"
echo "$(date +%F_%T) done"
