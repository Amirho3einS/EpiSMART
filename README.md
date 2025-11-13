# EpiSMART: Epileptic Seizure Monitoring with Annotation-Reduced Training

This repository provides a complete pipeline for preparing data, training Leave-One-Out (LOO) baseline models, and evaluating the EpiSMART algorithm for seizure detection using the CHB-MIT Scalp EEG dataset.

---

## 📁 Data Preparation

### 1. Convert CHB-MIT Dataset to BIDS Format

Use the following tool to convert the CHB-MIT dataset into a BIDS-compliant format:

🔗 https://github.com/esl-epfl/epilepsy2bids.git

### 2. Convert BIDS to Parquet Format

Use this repository to convert BIDS-formatted data to Parquet files:

🔗 https://github.com/Amirho3einS/BIDS2Parquet.git

Each patient will have:
- One `.parquet` file with EEG signals
- One `.json` file with metadata

Expected folder structure:

```bash
├── parquet_dir
│   ├── 01
│   │   ├── 01.parquet
│   │   ├── 01_meta_data.json
│   ├── 02
│   │   ├── 02.parquet
│   │   ├── 02_meta_data.json
│   ...
│   ├── 24
│   │   ├── 24.parquet
│   │   ├── 24_meta_data.json
```

---

## 🛠️ Environment Setup

Install the required environment using:

```bash
conda create -n epismart python=3.10 pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y
conda activate epismart
pip install -r requirements.txt
```

---

## Step 1: Train Leave-One-Out (LOO) Models

Train LOO base models:

```bash
python train_global_model.py \
    --parq_path <path_to_parquet> \
    --results_dir <path_to_results> \
    --test_patient <patient_id>
```

Model output:
```
<results_dir>/LOO_<patient_id>/best_model.pth
```

To automate training and move models to `global_models/`:

```bash
./scripts/train_global_models.sh \
    --parq_path <path_to_parquet> \
    --results_dir <path_to_results> \
    --labels_dir <path_to_labels>
```

---

## ⚙️ Step 2: Running Experiments

Run the EpiSMART algorithm:

```bash
python train.py \
    --parq_path <path_to_parquet> \
    --results_dir <path_to_results> \
    --algorithm EpiSMART \
    --exp_name <experiment_name> \
    --test_patient <patient_id> \
    --seed <random_seed> \
    --threshold <entropy_threshold> \
    --neighborhood <neighborhood_size> \
    --update_count <update_count_threshold> \
    --addS
```

### 📜 Automation Scripts

Use the following scripts from the `scripts/` folder to run experiments across all patients:

- `epismart.bash`: Run EpiSMART on all patients
- `hyperparameter.bash`: Hyperparameter exploration (Section IV.B.2 of the paper)
- `ablation.bash`: Random sampling ablation (Section IV.C.1)
- `ablation_adds.bash`: Sampling + predicted seizures (Section IV.C.1)

> ⚠️ **Caution**: These scripts run in parallel. Monitor system resources during execution.

### 🧾 Check Logs

To monitor finished experiments:

```bash
python utils/exp_check.py --logs_dir <path_to_logs>
```

---

## 📄 Output Labels

Labels are saved in:

```
labels/<experiment_name>/<patient_id>.csv
```

Format:

```csv
index,true_label,predicted_label,start,end,segment_id
```

---

## 📊 Step 3: Results Analysis

Evaluate the algorithm:

```bash
python analyse_results.py \
    --labels_dir <path_to_labels> \
    --results_dir <path_to_results> \
    --sotre_dir <path_result_table>
```

This script outputs a `.csv` file with the following mean and std of the following metrics:

- F1 Score
- False Alarm Rate (FAR)
- Sampling Cost
- Update Cost

---
🔌 Power Measurement

To check the power measurement setup and scripts used in our experiments, please refer to the following repository:

🔗 [repo](https://github.com/FrancescoPoluzzi/SpresenseEEGfeeder)

---

## 📬 Contact

For questions or support, contact: [amirhossein.shahbazinia@epfl.ch](mailto:amirhossein.shahbazinia@epfl.ch)

---

## 📚 Citation

If you use this code or data processing pipeline in your research, please cite the following paper:

```bibtex
@article{amirhossein2025epismart,
  title     = {Personalization on a Budget: Minimally-Labeled Continual Learning for Resource-Efficient Seizure Detection},
  author    = {Shahbazinia, Amirhossein and Others},
  journal   = {arXiv preprint arXiv:2509.13974},
  year      = {2025},
  url       = {https://arxiv.org/abs/2509.13974}
}
```

> 🔖 *Citation will be updated once the paper is officially published.*
