# PEFT Evaluation

**Authors:** Ishan Meher, Param Desai, Jet Lin

# Instructions Please Install the pixi conda package manager

**Link: [Pixi Documentation](https://pixi.prefix.dev/latest/installation/)**

```bash
# Install Pixi with the following command (Macos):
brew install pixi

# Linux Installation:
curl -fsSL https://pixi.sh/install.sh | sh

```

# Data Result Statistics:

The data that we collected is stored here in the following box storage at
**[Box Data Results Statistics](https://ucdavis.box.com/s/tm6fb5hv475oy5ixrsveo0g3s1mh2unx)**

# Initialize Project Dependencies in Root Directory

pixi install in the root directory of the project.

```bash
# Pixi targets your system architecture (Macos, Linux, Linux - NVIDIA)
pixi install

# Nvidia setup
pixi install -e cuda

# Macos M-Series
# NOTE macos requires the frozen to avoid lockfile re-resolution
# The code primarily runs in a linux environment with NVIDAI CUDA-based gpu
pixi install -e macos --frozen
```

## Test that the project has been correctly initialized

pixi install in the root directory of the project.

For Nvidia based systems, you can run the following command to test that the project has been correctly initialized:


# Alternatively, use the mamba environment provided at:
```bash
environment.yml

NOTE:
the project was intended to be compiled with pixi package manager
```

# Programs to be ran:

### Training Programs

```bash
# LoRA
pixi run train_lora

# Phase LoRA
pixi run train_phase_lora

# QLoRA
pixi run train_qlora

# LoRA-SP
pixi run train_lorasp
```

### Simulation Programs

```bash
# LoRA closed-loop evaluation
pixi run lora_simul

# LoRA simulation (Pixi)
pixi run lora_simul_pixi

# Phase LoRA simulation
pixi run phase_lora_simul

# QLoRA simulation (Pixi)
pixi run qlora_simul_pixi
```

## Testing Instructions

```bash
# Pixi targets your system architecture (Macos, Linux, Linux - NVIDIA)

# Test SmolVLA
pixi run -e {macos,cuda} test-smolvla

# Test Tensor Batching
pixi run -e {macos,cuda} test-tensor-batching

# Test Mock Action SmolVLA
pixi run -e {macos,cuda} test-mock-action-smolvla
```

# Macos Instructions:
Note: You may need to run with the ```--frozen``` flag
This is because the pixi.toml and most of the configuration was generated for a nvidia based system with cuda.
Commands to be run are stored in the ```pixi.toml``` under

```
## LOOK HERE TO SEE WHAT COMMANDS TO RUN
[tasks]
````

Example:

```
pixi run -e macos --frozen install

# Sample Command
pixi run -e macos --frozen lint
```

For other systems

```bash
# Pixi targets your system architecture (Macos, Linux, Linux - NVIDIA)

# Test SmolVLA
pixi run test-smolvla

# Test Tensor Batching
pixi run test-tensor-batching

# Test Mock Action SmolVLA
pixi run test-mock-action-smolvla
```


## Generate Environment from Pixi
```bash
# Environment for cuda based systems (nvidia gpu with nvcc)
pixi workspace export conda-environment -e cuda > nvidia-environment.yml

# Macos
pixi workspace export conda-environment -e macos > environment.yml
```

## How to Synchronize Hive with External Storage(Box or SFTP):

Follow the tutorial at this link
**Link: [Data Transfer](https://docs.hpc.ucdavis.edu/data-transfer/)**

```bash
# Load rclone before usage
module load rclone

# Upload a file:
rclone copy ./localfile.txt mybox:/BackupFolder

#Download a file:
rclone copy mybox:/BackupFolder/file.txt ./localdir

# Sync a folder (mirror changes):
rclone sync ./localdir mybox:/RemoteDir --progress
```
