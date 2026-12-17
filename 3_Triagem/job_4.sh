#!/bin/bash
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH -p gpu
#SBATCH --gres=gpu:4090:1
#SBATCH --mem=32G

source ~/.bashrc
conda activate boltz2_env

diffusion_samples=1
recycling_steps=3
method="x-ray diffraction"

job_number=4

# Remove cache de uma execução anterior, se houver, e cria um novo
rm -rf "cache_${job_number}"
mkdir -p "cache_${job_number}"

# Roda as predições do Boltz-2
singularity run --nv ~/boltz2_novo.sif boltz predict "yamls_${job_number}/" --cache "cache_${job_number}/" --no_kernels --recycling_steps $recycling_steps --use_potentials --diffusion_samples $diffusion_samples --method "$method"
