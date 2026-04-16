#!/bin/bash
#SBATCH --job-name=cellflow ## specify job name
#SBATCH --nodes=1 ## request 1 node 
#SBATCH --mem=80G ## request 8G memory
#SBATCH --cpus-per-task=4 ## request 4 cpus/cores per job
#SBATCH --time=24:00:00 ## specify job running time for 24 hrs
#SBATCH --output=./SLURM_OUT/%j_%x_%u.out ## specify slurm output file directory
#SBATCH --error=./SLURM_OUT/%j_%x_%u.err ## specify slurm error file directory
#SBATCH --mail-user=cgibeil@emory.edu

cd /home/cgibeil/weinstocklab/projects/cgibeil/CellFlow

mkdir -p ./SLURM_OUT/

pixi run python ineuron_predict.py
