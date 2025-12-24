1. Python Environment Setup
Using Conda
# Create conda environment from requirements file
conda create --name graph-mamba --file requirements_conda.txt
conda activate graph-mamba
conda clean --all


If you encounter issues with Mamba installation, see: https://github.com/state-spaces/mamba

Alternative Installation via Poetry
# Refer to poetry_steps.txt for installation instructions

2. Running Graph-Mamba
conda activate graph-mamba

# Example: run Graph-Mamba on demo dataset
python main.py --cfg configs/Mamba/peptides-func-EX.yaml wandb.use False


You can adjust wandb settings as needed.

3. Instructions for Use

Modify a configuration file in configs/Mamba/ for your dataset or experiment.

Activate the conda environment: conda activate graph-mamba.

Run main.py with the chosen configuration.

Monitor the console output for training progress and metrics.

4. System Requirements

Python 3.9 or above

PyTorch >= 2.0

PyG >= 2.3 and/or DGL >= 1.1

CUDA-enabled GPU recommended for training

Tested on Linux 