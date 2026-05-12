#!/bin/bash
#SBATCH -A <project_name> -p <partition>
#SBATCH --gpus-per-node=<gpu_type>:1
#SBATCH --time=12:00:00
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --error=%J_error.out
#SBATCH --output=%J_output.out

cd <repo_dir>

export PYTHONPATH=${PWD}:$PYTHONPATH

export command="apptainer exec --nv scripts/apptainer/lundprobe.sif python scripts/train_ProbUnet.py \
  --lr <lr> \
  --beta <beta> \
  --latent <latent> \
  --loss <loss> \
  --root_dir <root_dir> \
  --epochs 200 \
  --batch 1 \
  --patience 30 \
  --is_comet 1"

echo "$command"
srun $command &
wait
