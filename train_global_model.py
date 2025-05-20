# %%
import os
import argparse as ap
import time
import random
import numpy as np
import logging
import sys

from tqdm import tqdm
import torch
from src.datasets import CHBMITParquetDataset
from src.models import FCN
from src.utils import train, validate


# %%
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


# %%
def main():
    # Set up the configuration
    parser = ap.ArgumentParser()
    parser.add_argument(
        "--test_patient", type=int, default=1, help="paitent ID for test"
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
    parser.add_argument(
        "--seed", type=int, default=0, help="seed random number"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="input batch size for training (default: 256)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="number of epochs to train (default: 100)",
    )
    args = parser.parse_args()

    parq_base_path = args.parq_path
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)
    exp_name = f"LOO_{args.test_patient}"
    exp_dir = os.path.join(results_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    logger = setup_logger(os.path.join(exp_dir, f"{exp_name}.log"))
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True

    all_subjects = [f"{i:02}" for i in range(1, 25)]
    test_subject = all_subjects[args.test_patient - 1]
    train_subjects = [sub for sub in all_subjects if sub != test_subject]
    parq_files = []
    for subject in train_subjects:
        parq_files.append(
            os.path.join(parq_base_path, f"{subject}", f"{subject}.parquet")
        )
    # Building the dataset
    window_size_sec = 4
    stride_sec = 0.25  # seizure samples * 64
    group_size = 512  # Depends on the parquet files
    fs = 256  # Sampling rate
    mode = "train"
    balance = True  # balance the dataset
    val_ratio = 0.2
    dataset = CHBMITParquetDataset(
        parq_files,
        window_size_sec=window_size_sec,
        stride_sec=stride_sec,
        group_size=group_size,
        fs=fs,
        mode=mode,
        balance=balance,
        val_ratio=val_ratio,
    )
    train_dataset, val_dataset = dataset.split_dataset()

    # Create DataLoaders
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=64,
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=64,
    )

    # Handling the modules for training
    criterion = torch.nn.CrossEntropyLoss()
    criterion.to(device)

    model = FCN(in_channels=18)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=10, verbose=True
    )

    # Call the train function
    train(
        train_dataloader,
        val_dataloader,
        model,
        epochs=args.epochs,
        criterion=criterion,
        optimizer=optimizer,
        patience=20,
        device=device,
        checkpoint_dir=checkpoint_dir,
        logger=logger,
        scheduler=scheduler,
    )

    # Testing the model for test subject
    test_parq = os.path.join(
        parq_base_path, f"{test_subject}", f"{test_subject}.parquet"
    )
    test_dataset = CHBMITParquetDataset(
        [test_parq],
        window_size_sec=window_size_sec,
        stride_sec=window_size_sec,
        group_size=group_size,
        fs=fs,
        mode="test",
        balance=False,
        val_ratio=1.0,
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=64,
    )
    logger.info(f"Testing the model for subject {test_subject}")

    loss, f1_score, metrics = validate(
        test_dataloader,
        model,
        criterion,
        device=device,
    )

    logger.info(
        f"Loss = {loss:.6f}, F1 = {f1_score:.4f},"
        f"Precision = {metrics['precision']:.4f}, "
        f"Recall = {metrics['recall']:.4f}, FPR = {metrics['fpr']:.4f}"
    )


if __name__ == "__main__":
    main()
