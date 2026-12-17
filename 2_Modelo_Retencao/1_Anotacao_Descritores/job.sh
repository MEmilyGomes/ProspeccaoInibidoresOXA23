#!/bin/bash
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH -p cpu
#SBATCH --mem=8G
#SBATCH --time=24:00:00
 
source ~/.bashrc
conda activate ilumpy
 
python anotacao_descritores.py
