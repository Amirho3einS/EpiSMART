#!/bin/bash

# global_models.bash
# Script to train global models as described in the README.md

# Default values for arguments
parq_path=""
results_dir=""

# Parse arguments
while getopts "p:r:l:" opt; do
    case $opt in
        p) parq_path="$OPTARG" ;;
        r) results_dir="$OPTARG" ;;
        l) labels_dir="$OPTARG" ;;
        *) echo "Usage: $0 -p <parq_path> -r <results_dir> -l <labels_dir>"
           exit 1 ;;
    esac
done

# Check if required arguments are provided
if [[ -z "$parq_path" || -z "$results_dir" ]]; then
    echo "Error: Both -p <parq_path> and -r <results_dir> are required."
    exit 1
fi


# Create a logs directory if it doesn't exist
mkdir -p logs

# List of the patients from 1 to 24
patients=({1..24})

for patient in "${patients[@]}"; do
    # Create a log file for each patient
    log_file="logs/patient_${patient}_train.log"
    
    # Run the training script in the background and redirect output to the log file
    echo "Training global model for patient $patient..."
    python train_global_model.py \
        --parq_path "$parq_path" \
        --results_dir "$results_dir" \
        --test_patient "$patient" \
        > "$log_file" 2>&1
done

# Copying all the best models to the global_models directory
mkdir -p "global_models"

for patient in "${patients[@]}"; do
    patient_id=$(printf "%02d" "$patient")
    cp "$results_dir/LOO_${patient}/checkpoints/best_model.pth" "global_models/base_model_pat_${patient_id}.pth"
done

echo "All global models trained."

# Evaluating
for patient in "${patients[@]}"; do
    # Create a log file for each patient
    log_file="logs/patient_${patient}_train.log"
    
    # Run the training script in the background and redirect output to the log file
    echo "Training global model for patient $patient..."
    python eval.py \
        --parq_path "$parq_path" \
        --results_dir "$results_dir" \
        --labels_dir "$labels_dir" \
        --test_patient "$patient" \
        --exp_name "$exp_name" \
        >> "$eval_log" 2>&1
done

echo "All global models Evaluated."