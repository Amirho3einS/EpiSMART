import sys
import torch
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: torch.nn.Module,
    epochs: int,
    criterion,
    optimizer,
    patience: int,
    device,
    checkpoint_dir: str,
    logger: logging.Logger,
    scheduler=None,
):
    """
    Train the model, with the ability to resume training from the latest checkpoint.
    Saves the best model and logs training progress.

    Args:
        train_loader (DataLoader): DataLoader for the training dataset.
        val_loader (DataLoader): DataLoader for the validation dataset.
        model (torch.nn.Module): Model to be trained.
        epochs (int): Total number of epochs for training.
        criterion: Loss function.
        optimizer: Optimizer for the model.
        device: Device to train on (e.g. 'cpu' or 'cuda').
        checkpoint_dir (str): Directory to save checkpoints.
        logger (logging.Logger): Logger for logging training progress.
        scheduler: Learning rate scheduler (optional).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    start_epoch = 0
    best_metric = -1
    patience_counter = 0
    best_model_file = os.path.join(checkpoint_dir, "best_model.pth")

    # Check for the latest checkpoint
    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir) if f.startswith("epoch_")
    ]
    if checkpoint_files:
        latest_epoch = max(
            int(f.split("_")[1].split(".")[0]) for f in checkpoint_files
        )
        last_checkpoint_file = os.path.join(
            checkpoint_dir, f"epoch_{latest_epoch}.pth"
        )

        if os.path.exists(last_checkpoint_file):
            checkpoint = torch.load(last_checkpoint_file)
            model.load_state_dict(checkpoint["state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            best_metric = checkpoint["best_f1"]
            start_epoch = checkpoint["epoch"] + 1
            logger.info(
                f"Resuming from epoch {checkpoint['epoch']} with best F1 = {best_metric:.4f}"
            )

    # Start training
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0
        for data, target in tqdm(
            train_loader, desc="Training Progress", file=sys.stdout
        ):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader.dataset)

        # Validation
        val_loss, val_f1, metrics = validate(
            val_loader, model, criterion, device
        )

        logger.info(
            f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}, "
            f"Val F1 = {val_f1:.4f}, Precision = {metrics['precision']:.4f}, "
            f"Recall = {metrics['recall']:.4f}, FPR = {metrics['fpr']:.4f}"
        )

        # Save the best model based on F1 score
        is_best = val_f1 > best_metric
        if is_best:
            best_metric = val_f1
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "best_f1": best_metric,
                    "optimizer": optimizer.state_dict(),
                },
                best_model_file,
            )
            logger.info(
                f"Best model saved at epoch {epoch} with F1 = {best_metric:.4f}"
            )
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(
                "Early stopping due to no improvement in validation loss."
            )
            break

        # Save current epoch checkpoint
        checkpoint_file = os.path.join(checkpoint_dir, f"epoch_{epoch}.pth")
        torch.save(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_f1": best_metric,
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_file,
        )
        logger.info(f"Checkpoint saved for epoch {epoch}")

        # Update learning rate scheduler
        if scheduler:
            if isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()

    logger.info(f"Training completed. Best F1 score: {best_metric:.4f}")


def fine_tune(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: torch.nn.Module,
    epochs: int,
    criterion,
    optimizer,
    patience: int,
    device,
    logger: logging.Logger,
    scheduler=None,
):
    """
    Train the model, with the ability to resume training from the latest checkpoint.
    Saves the best model and logs training progress.

    Args:
        train_loader (DataLoader): DataLoader for the training dataset.
        val_loader (DataLoader): DataLoader for the validation dataset.
        model (torch.nn.Module): Model to be trained.
        epochs (int): Total number of epochs for training.
        criterion: Loss function.
        optimizer: Optimizer for the model.
        device: Device to train on (e.g. 'cpu' or 'cuda').
        logger (logging.Logger): Logger for logging training progress.
        scheduler: Learning rate scheduler (optional).
    """
    start_epoch = 0
    best_metric = -1
    patience_counter = 0

    # Start training
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0
        for data, target in tqdm(
            train_loader, desc="Training Progress", file=sys.stdout
        ):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader.dataset)

        # Validation
        val_loss, val_f1, metrics = validate(
            val_loader, model, criterion, device
        )

        logger.info(
            f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}, "
            f"Val F1 = {val_f1:.4f}, Precision = {metrics['precision']:.4f}, "
            f"Recall = {metrics['recall']:.4f}, FPR = {metrics['fpr']:.4f}"
        )

        # Save the best model based on F1 score
        is_best = val_f1 > best_metric
        if is_best:
            best_metric = val_f1
            patience_counter = 0
            best_model_state = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_f1": best_metric,
            }
            logger.info(
                f"Best model saved at epoch {epoch} with F1 = {best_metric:.4f}"
            )
        # Storing last best model without touching the patience counter
        elif val_f1 == best_metric:
            best_model_state = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_f1": best_metric,
            }
            logger.info(
                f"Best model saved at epoch {epoch} with F1 = {best_metric:.4f}"
            )
            patience_counter += 1
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(
                "Early stopping due to no improvement in validation loss."
            )
            break

        # Update learning rate scheduler
        if scheduler:
            if isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()
            # # Log the current learning rate using get_last_lr()
            # current_lr = scheduler.get_last_lr()
            # logger.info(f"Epoch {epoch}: Learning rate = {current_lr}")

    logger.info(f"Training completed. Best F1 score: {best_metric:.4f}")
    return best_model_state


def validate(val_loader, model, criterion, device):
    """
    Validate the model on the validation dataset, returning F1 score and additional metrics.

    Args:
        val_loader (DataLoader): DataLoader for the validation dataset.
        model (torch.nn.Module): Model to be validated.
        criterion: Loss function.
        device: Device to validate on (e.g. 'cpu' or 'cuda').

    Returns:
        tuple: Validation loss, F1 score, and a dictionary of other metrics.
    """
    model.eval()
    val_loss = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            val_loss += loss.item()

            preds = output.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    val_loss /= len(val_loader.dataset)
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Compute the metrics (F1, precision, recall, FPR)
    metrics = compute_metrics(all_targets, all_preds)
    val_f1 = metrics["f1"]

    return val_loss, val_f1, metrics


def compute_metrics(true_labels, pred_labels):
    """
    Compute evaluation metrics such as Precision, Recall, F1-Score, and False Positive Rate (FPR).
    """
    # Calculate Precision, Recall, and F1-Score
    precision = precision_score(
        true_labels, pred_labels, average="macro", zero_division=0
    )
    recall = recall_score(
        true_labels, pred_labels, average="macro", zero_division=0
    )
    f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)

    # Compute confusion matrix
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()

    # Calculate False Positive Rate (FPR)
    if fp + tn > 0:
        fpr = fp / (fp + tn)
    else:
        fpr = 0.0  # Handle the case where there are no true negatives or false positives

    # Return metrics, with f1 as the primary metric for evaluation
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,  # False Positive Rate
    }
