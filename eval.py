import os
import argparse as ap
import numpy as np
import logging
import sys
import pandas as pd

from tqdm import tqdm
import torch
from src.models import FCN
from src.data_stream import DataStream

WIN_SIZE = 4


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


def custom_collate_fn(batch):
    # Unpack the batch
    indices = [item[0] for item in batch]
    data = [item[1][0] for item in batch]
    labels = [item[1][1] for item in batch]
    infos = [item[2] for item in batch]

    # Convert data to tensors if necessary
    data = [
        torch.tensor(d) if not isinstance(d, torch.Tensor) else d for d in data
    ]

    # Stack data tensors
    data = torch.stack(data)

    return data, labels, indices, infos


def get_model_times(model_base_dir, args):
    if "LOO" in args.exp_name:
        # For LOO mode, we consider only one model at time 0
        model_times = [900]  # Skipping the first hour
    else:
        # For continual learning mode, fetch model times from checkpoint filenames
        model_files = [
            f
            for f in os.listdir(model_base_dir)
            if f.startswith("model_") and f.endswith(".pth")
        ]
        model_times = []
        for f in model_files:
            # Extract time from filename, assuming format 'model_{time}.pth'
            time_str = f[len("model_") : -len(".pth")]
            try:
                time_int = int(time_str)
                model_times.append(time_int)
            except ValueError:
                continue  # Skip files that don't match the pattern
        model_times.sort()
        if not model_times or model_times[0] != 900:
            model_times = [900] + model_times
    return model_times


def load_model(model_time, model_base_dir, device, args):
    # Load the model corresponding to the model_time
    model_path = os.path.join(model_base_dir, f"model_{model_time}.pth")
    if not os.path.exists(model_path):
        if model_time != 900:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        model_path = os.path.join(
            "global_models", f"base_pat_{args.test_patient:02}.pth"
        )
        print(f"Model file {model_time} not found, using {model_path}")

    model = FCN(in_channels=18)
    model.load_state_dict(torch.load(model_path)["state_dict"])
    model.to(device)
    model.eval()
    return model


def save_results(all_outputs, all_labels, all_indices, all_infos, save_path):
    all_outputs = torch.cat(all_outputs)
    # Convert outputs to numpy arrays
    all_outputs_np = all_outputs.numpy()

    # Create a DataFrame
    df = pd.DataFrame(
        {
            "index": all_indices,
            "true_label": all_labels,
            "predicted_label": all_outputs_np,
            "start": [info["start_time"] for info in all_infos],
            "end": [info["end_time"] for info in all_infos],
            "segment_id": [info["segment_id"] for info in all_infos],
        }
    )

    # Save to CSV
    df.to_csv(save_path, index=False)


# %%
def main():
    parser = ap.ArgumentParser()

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
        "--labels_dir",
        type=str,
        default="labels",
        help="Path to the results directory",
    )
    parser.add_argument(
        "--test_patient", type=int, default=1, help="Patient ID for test"
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="exp1",
        help="Experiment name: 'LOO', ...",
    )
    parser.add_argument(
        "--full_res",
        action="store_true",
        help="Whether to save full results or not",
    )
    parser.add_argument(
        "--convert_data",
        action="store_true",
        help="Whether to convert data to order (for old data compability) or not",
    )
    args = parser.parse_args()

    labels_dir = args.labels_dir
    exp_dir = os.path.join(labels_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    # Patient directory
    patient_dir = os.path.join(exp_dir, f"patient_{args.test_patient}")
    os.makedirs(patient_dir, exist_ok=True)

    # Listing all of the parquet files
    all_subjects = [f"{i:02}" for i in range(1, 25)]
    test_subject = all_subjects[args.test_patient - 1]

    test_parq = os.path.join(
        args.parq_path, f"{test_subject}", f"{test_subject}.parquet"
    )
    data_stream = DataStream(
        test_parq, test_stride=1, convert_order=args.convert_data
    )

    test_dataloader = torch.utils.data.DataLoader(
        data_stream,
        batch_size=256,
        collate_fn=custom_collate_fn,
        shuffle=False,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Define the model base directory
    if "LOO" in args.exp_name:
        model_base_dir = "global_models"
    else:
        models_dir = os.path.join(args.results_dir, args.exp_name)
        patient_models_dir = os.path.join(models_dir, f"{test_subject}")
        model_base_dir = os.path.join(patient_models_dir, "checkpoints")

    # Get model times
    model_times = get_model_times(model_base_dir, args)
    model_times.sort()

    #################################
    # Section for continual results #
    model_time_index = 0
    current_model_time = model_times[model_time_index]

    # Determine the next model time
    if model_time_index + 1 < len(model_times):
        next_model_time = WIN_SIZE * model_times[model_time_index + 1]
    else:
        next_model_time = None

    # Load the initial model
    model = load_model(current_model_time, model_base_dir, device, args)
    model_dict = {current_model_time: model}

    all_outputs = []
    all_labels = []
    all_indices = []
    all_infos = []

    if not args.full_res:
        for data, labels, indices, infos in tqdm(test_dataloader):
            indices_np = np.array(indices)

            # Skip data before the first model time (for 'cl' mode)
            if indices_np[-1] < WIN_SIZE * model_times[0]:
                continue

            batch_start = (
                0
                if indices_np[0] > WIN_SIZE * model_times[0]
                else indices_np[0]
            )  # Ignoring data before the first model time
            batch_end = len(indices)

            while batch_start < batch_end:
                # Check if next_model_time is None or batch indices are before next_model_time
                if (
                    next_model_time is None
                    or indices_np[batch_end - 1] < next_model_time
                ):
                    # All remaining data in batch is processed with current model
                    data_sub = data[batch_start:batch_end]
                    labels_sub = labels[batch_start:batch_end]
                    indices_sub = indices[batch_start:batch_end]
                    infos_sub = infos[batch_start:batch_end]

                    data_sub = data_sub.float().to(device)

                    # Forward pass
                    outputs = model(data_sub)
                    preds = outputs.argmax(dim=1)

                    # Collect outputs and other info
                    all_outputs.append(preds.detach().cpu())
                    all_labels.extend(labels_sub)
                    all_indices.extend(indices_sub)
                    all_infos.extend(infos_sub)

                    # Move to next batch
                    break
                else:
                    # Batch crosses model time boundary
                    # Find split index
                    split_index = (
                        np.searchsorted(
                            indices_np[batch_start:batch_end],
                            next_model_time,
                            side="left",
                        )
                        + batch_start
                    )
                    print("the split index is: ", split_index)
                    if split_index != 0:
                        # Process data up to split_index with current model
                        data_sub = data[batch_start:split_index]
                        labels_sub = labels[batch_start:split_index]
                        indices_sub = indices[batch_start:split_index]
                        infos_sub = infos[batch_start:split_index]

                        data_sub = data_sub.float().to(device)

                        # Forward pass
                        outputs = model(data_sub)
                        preds = outputs.argmax(dim=1)

                        # Collect outputs and other info
                        all_outputs.append(preds.detach().cpu())
                        all_labels.extend(labels_sub)
                        all_indices.extend(indices_sub)
                        all_infos.extend(infos_sub)

                    # Update batch_start
                    batch_start = split_index

                    # Update model_time_index and load next model
                    model_time_index += 1

                    if model_time_index < len(model_times):
                        current_model_time = model_times[model_time_index]
                        if model_time_index + 1 < len(model_times):
                            next_model_time = (
                                WIN_SIZE * model_times[model_time_index + 1]
                            )
                        else:
                            next_model_time = None

                        # Load new model if not already loaded
                        if current_model_time in model_dict:
                            model = model_dict[current_model_time]
                        else:
                            model = load_model(
                                current_model_time,
                                model_base_dir,
                                device,
                                args,
                            )
                            model_dict[current_model_time] = model
                    else:
                        # No more models; process remaining data with the last model
                        next_model_time = None

        # After processing all batches, concatenate results and save
        if len(all_outputs) > 0:
            save_path = os.path.join(
                patient_dir, f"results_{args.exp_name}_pat_{test_subject}.csv"
            )
            save_results(
                all_outputs, all_labels, all_indices, all_infos, save_path
            )
        else:
            print(
                "No data was processed. Check if your data indices align with the model times."
            )
    #################################
    # Section for detailed resultss #
    else:
        for t in model_times[:1]:
            print(f"********* Evaluation for model time: {t}")

            # Load the initial model
            model = load_model(t, model_base_dir, device, args)

            all_outputs = []
            all_labels = []
            all_indices = []
            all_infos = []

            for data, labels, indices, infos in tqdm(test_dataloader):
                indices_np = np.array(indices)

                # Skip data before the first model time (for 'cl' mode)
                if indices_np[-1] <= WIN_SIZE * model_times[0]:
                    continue

                batch_start = (
                    0
                    if indices_np[0] > WIN_SIZE * model_times[0]
                    else WIN_SIZE * model_times[0] - indices_np[0]
                )  # Ignoring data before the first model time
                batch_end = len(indices)
                # print(batch_start, batch_end)
                # All remaining data in batch is processed with current model
                data_sub = data[batch_start:batch_end]
                labels_sub = labels[batch_start:batch_end]
                indices_sub = indices[batch_start:batch_end]
                infos_sub = infos[batch_start:batch_end]

                data_sub = data_sub.float().to(device)

                # Forward pass
                outputs = model(data_sub)
                preds = outputs.argmax(dim=1)

                # Collect outputs and other info
                all_outputs.append(preds.detach().cpu())
                all_labels.extend(labels_sub)
                all_indices.extend(indices_sub)
                all_infos.extend(infos_sub)

            # After processing all batches, concatenate results and save
            if len(all_outputs) > 0:
                save_path = os.path.join(
                    patient_dir,
                    f"results_{args.exp_name}_pat_{test_subject}_{t}.csv",
                )
                save_results(
                    all_outputs, all_labels, all_indices, all_infos, save_path
                )
            else:
                print(
                    "No data was processed. Check if your data indices align with the model times."
                )


if __name__ == "__main__":
    main()
