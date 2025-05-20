#!/bin/bash

# Function to handle SIGINT (Ctrl+C)
cleanup() {
    echo "Interrupt received. Terminating script and subprocesses..."
    # Kill all background jobs in the process group
    kill -- -$$
    exit 1
}

# Trap SIGINT and call the cleanup function
trap cleanup SIGINT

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
# patients=(1)

# Array to store PIDs
pids=()
# Set -e to exit immediately if a command exits with a non-zero status
set -e

# Function to wait for all background processes and check exit status
wait_for_processes() {
    local exit_status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || exit_status=$?
        if [ "$exit_status" -ne 0 ]; then
            echo "Error: A subprocess exited with status $exit_status."
            # Terminate all subprocesses
            cleanup
            break
        fi
    done
}

# Herein we wait for seeds to run one by one. Patients are shuffled and run in parallel.
seeds=(1 2 3)
thresholds=(1e-7 1e-5 1e-3 1e-1)
neighborhoods=(0)
update_counts=(5 10 15 20 30)

for seed in "${seeds[@]}"; do
    # Iterate over each combination of hyperparameters in parallel
    for threshold in "${thresholds[@]}"; do
        for neighborhood in "${neighborhoods[@]}"; do
            for update_count in "${update_counts[@]}"; do
                # Construct the experiment name
                exp_name="hyper_${threshold}_N${neighborhood}_${update_count}_S${seed}"

                # Shuffle the patients array
                shuffled_patients=($(shuf -e "${patients[@]}"))

                # Run train.py for each patient sequentially
                for patient in "${shuffled_patients[@]}"; do
                    (
                    echo "Processing Patient: $patient with threshold=$threshold, neighborhood=$neighborhood, update_count=$update_count"

                    # Define log file for train.py
                    main_log="logs/train_${exp_name}_patient_${patient}.log"

                    # Run train.py and redirect output
                    python train.py \
                        --parq_path "$parq_path" \
                        --results_dir "$results_dir" \
                        --algorithm UpdateRandom \
                        --exp_name "$exp_name" \
                        --test_patient "$patient" \
                        --seed "$seed" \
                        >> "$main_log" 2>&1


                    echo "Completed train.py for Patient $patient with exp_name=$exp_name" | tee -a "$main_log"

                    echo "Evaluating Patient: $patient with exp_name=$exp_name"

                    # Define log file for eval.py
                    eval_log="logs/eval_${exp_name}_patient_${patient}.log"

                    # Run eval.py and redirect output
                    python eval.py \
                        --parq_path "$parq_path" \
                        --results_dir "$results_dir" \
                        --labels_dir "$labels_dir" \
                        --test_patient "$patient" \
                        --exp_name "$exp_name" \
                        >> "$eval_log" 2>&1

                    echo "Completed eval.py for Patient $patient with exp_name=$exp_name" | tee -a "$eval_log"

                    ) &  # Run the subshell in the background
                    # Collect the PID of the background subshell
                    pids+=($!)
                done

                # Wait for all background processes to finish
                wait_for_processes

done



# Wait for all background processes to finish
wait_for_processes

echo "Script completed successfully."
exit 0