import os
import argparse as ap
import shutil
import time
from collections import deque
import random
import numpy as np
import logging
import sys

import torch

from src.algorithm import EpiSMART, UpdateRandom
from src.data_stream import DataStream
from src.models import FCN


# Set up logging
def setup_logger(log_file):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # Create file handler to log to file
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    # Create console handler to log to console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # Set formatter for both handlers
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def main():
    parser = ap.ArgumentParser()
    parser.add_argument(
        "--test_patient", type=int, default=1, help="paitent ID for test"
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="test",
        help="Name of the experiment",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="EpiSMART",
        help="Algorithm to be used",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed random number"
    )
    # parser for threshold
    parser.add_argument(
        "--threshold", type=float, default=1e-5, help="threshold for entropy"
    )
    # parser for neighborhood
    parser.add_argument(
        "--neighborhood", type=int, default=0, help="neighborhood for sampling"
    )
    # parser for update count
    parser.add_argument(
        "--update_count", type=int, default=15, help="update count threshold"
    )
    # parser for addS
    parser.add_argument(
        "--addS",
        action="store_true",
        help="Whether to store predicted seizure samples",
    )
    parser.add_argument(
        "--parq_path",
        type=str,
        default=".",
        help="Path to the parquet directory",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Path to the results directory",
    )
    opt = parser.parse_args()
    exp_name = opt.exp_name
    parq_base_path = opt.parq_path
    results_dir = opt.results_dir

    # Creating the experiment directory for the patient
    exp_dir = os.path.join(results_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    exp_dir = os.path.join(exp_dir, f"{opt.test_patient:02}")
    os.makedirs(exp_dir, exist_ok=True)

    opt.logger = setup_logger(os.path.join(exp_dir, f"{exp_name}.log"))

    log_file_path = os.path.join(exp_dir, f"{exp_name}.log")

    def get_last_non_empty_line(file_path, max_lines=10):
        """
        Reads the last few lines of a file and returns the last non-empty line.
        """
        with open(file_path, "r") as f:
            # Use deque to efficiently read the last max_lines lines
            lines = deque(f, maxlen=max_lines)
            # Remove any trailing newline characters and whitespace
            lines = [line.rstrip() for line in lines if line.strip()]
            if lines:
                return lines[-1]
        return ""

    # Check if the log file exists
    if os.path.isfile(log_file_path):
        last_line = get_last_non_empty_line(log_file_path)
        if "INFO - Finished processing all samples" in last_line:
            print(f"{exp_name} is already done for paitent {opt.test_patient}")
            sys.exit(0)

    # Handling the checkpoint directory
    opt.checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    # Remove the directory if it exists
    if os.path.exists(opt.checkpoint_dir):
        shutil.rmtree(opt.checkpoint_dir)
    os.makedirs(opt.checkpoint_dir, exist_ok=True)

    torch.manual_seed(opt.seed)
    random.seed(opt.seed)
    os.environ["PYTHONHASHSEED"] = str(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(opt.seed)
        torch.cuda.manual_seed_all(opt.seed)
        torch.backends.cudnn.deterministic = True

    # Initialize the DataStream with a parquet file
    all_subjects = [f"{i:02}" for i in range(1, 25)]
    test_subject = all_subjects[opt.test_patient - 1]
    test_parq = os.path.join(
        parq_base_path, f"{test_subject}", f"{test_subject}.parquet"
    )
    data_stream = DataStream(test_parq)
    opt.logger.info(f"Data stream initialized for patient {test_subject}.")

    # Setting up Algorithm parameters
    opt.mem_cap = 900
    opt.mem_samp = "Random"
    opt.ent_thresh = opt.threshold
    opt.ent_cnt_thresh = opt.update_count
    opt.device = "cuda" if torch.cuda.is_available() else "cpu"
    opt.first_update_thresh = 900
    opt.sample_neighborhood = opt.neighborhood
    opt.data_stream = data_stream
    opt.mem_new_old_ratio = 0.2
    opt.over_sample_stride = 256  # 0.25 seconds for seizure oversampling
    opt.min_update_interval = -1  # Default value
    opt.add_seizure_samples = opt.addS  # Adding detected seizure samples
    opt.do_first_update = True  # Default value

    # Setting up the model
    model_dir = os.path.join(
        "global_models", f"base_pat_{opt.test_patient:02}.pth"
    )
    model = FCN(in_channels=18)
    model.load_state_dict(torch.load(model_dir)["state_dict"])
    model.to(opt.device)

    # Reset the data stream
    opt.data_stream.reset()

    # Initialize the algorithm
    if opt.algorithm == "EpiSMART":
        opt.logger.info("Using EpiSMART algorithm")
        algorithm = EpiSMART(opt, model=model)
    elif opt.algorithm == "UpdateRandom":
        opt.logger.info("Using UpdateRandom algorithm")
        # For random sampling
        num_samples_per_day = 24 * 60 * 15  # 15 samples per minute
        opt.sample_prob = 6.5 * 15 / num_samples_per_day  # 6.5 minutes per day
        opt.update_prob = 6.3 / num_samples_per_day  # 6 updates per day
        algorithm = UpdateRandom(opt, model=model)
    else:
        raise ValueError(f"Unknown algorithm: {opt.algorithm}")

    for _ in range(len(data_stream)):
        # Get the next sample from the data stream
        sample = data_stream.get_next_sample()

        # prcoess the new data
        algorithm.process_new_data(sample)

        if sample[0] % 1000 == 0:
            opt.logger.info(f"Processed {sample[0]} Samples")
    opt.logger.info("Finished processing all samples")


if __name__ == "__main__":
    main()
