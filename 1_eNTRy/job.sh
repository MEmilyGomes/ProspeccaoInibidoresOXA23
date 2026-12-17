#!/bin/bash
#SBATCH --job-name=eNTRy
#SBATCH --partition=cpu
#SBATCH --array=0-4
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=logs/slurm_%A_%a.log
#SBATCH --error=logs/slurm_%A_%a.err

source ~/.bashrc
conda activate ilumpy

# Garantir que bibliotecas numéricas não criem
# threads extras dada uma CPU para cada array
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "========================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Array Job:    $SLURM_ARRAY_JOB_ID"
echo "Array Task:   $SLURM_ARRAY_TASK_ID"
echo "Node:         $SLURMD_NODENAME"
echo "CPUs:         $SLURM_CPUS_PER_TASK"
echo "Start:        $(date)"
echo "========================================"

python entry_csv.py

echo "========================================"
echo "End:          $(date)"
echo "========================================"
