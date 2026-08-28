# ISLES'26 Grand Challenge Docker Submission Package

This folder contains the complete, self-contained **Grand Challenge Docker Algorithm Submission Package** for the **ISLES'26 Preliminary Docker Evaluation (Sanity Check)** phase.

---

### 1. Challenge Specification Compliance

- **Mandatory Sanity Check Cases**: `sub-r001s001`, `sub-soop0468`.
- **Hardware Time Limit**: 7 minutes per case (Our model single-scan inference takes **~0.42 seconds**).
- **Resource Constraints**: $\le 32 \text{ GB DRAM}$, NVIDIA T4 Tensor Core GPU (16 GiB VRAM) or CPU.
- **Input Interfaces**:
  1. T1 Brain MRI (`/input/images/t1-brain-mri/*.nii.gz` or `.mha`)
  2. Stroke metadata (`/input/stroke-metadata.json`)
- **Output Interfaces**:
  1. Stroke Lesion Segmentation (`/output/images/stroke-lesion-segmentation/*.nii.gz` or `.mha` binary mask)
  2. Lesion Probability Map (`/output/images/lesion-probability-map/*.nii.gz` or `.mha` float probability map)

---

### 2. Folder Structure

```
isles26_docker_submission/
├── Dockerfile                  # Official Grand Challenge Docker container configuration
├── process.py                  # Main inference script executing PEFT 3D Attention U-Net
├── requirements.txt           # Python dependencies (torch, nibabel, numpy, scipy)
├── export_docker.bat          # Windows batch script to build & export docker archive
├── export_docker.sh           # Linux/Bash script to build & export docker archive
├── test_run.bat               # Script for running local Docker sanity check
├── checkpoints/
│   └── hybrid_model_best.pth  # Trained 302K parameter model weights
└── test_data/
    ├── input/                 # Mock input dir with test case sub-r001s001
    └── output/                # Generated lesion mask and probability map
```

---

### 3. Step-by-Step Submission Guide

#### Step A: Build & Export Docker Image
1. Open PowerShell or Command Prompt in the `isles26_docker_submission` folder.
2. Run the export script:
   ```cmd
   export_docker.bat
   ```
   *(Or on Linux/Mac: `./export_docker.sh`)*
3. This creates a compressed archive named:
   **`isles26_algorithm_submission.tar.gz`**

#### Step B: Test Sanity Check Locally (Optional)
Run the local test script to verify container input/output handling:
```cmd
test_run.bat
```

#### Step C: Upload to Grand Challenge
1. Log in to **[Grand Challenge ISLES'26 Submission Portal](https://isles-26.grand-challenge.org/evaluation/preliminary-docker-evaluation-sanity-check/submissions/create/)**.
2. Select **Preliminary Docker Evaluation (Sanity Check)** phase.
3. Upload **`isles26_algorithm_submission.tar.gz`** (or link your Docker image repository).
4. Click **Submit**. The platform will run the sanity check on cases `sub-r001s001` and `sub-soop0468`.
