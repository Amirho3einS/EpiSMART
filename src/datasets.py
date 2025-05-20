# %%
import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
import pyarrow.parquet as pq

import torch.multiprocessing as mp

mp.set_sharing_strategy("file_system")


# %%
class CHBMITParquetDataset(Dataset):
    """
    A PyTorch dataset for loading CHB-MIT Parquet files containing EEG data.
    Note : The dataset puts the exact label in the segments into the files.
    Args:
        parquet_files (list): List of paths to the Parquet files.
        window_size_sec (float): Size of the sliding window in seconds.
        stride_sec (float): Stride of the sliding window in seconds.
        group_size (int): Size of each row group in seconds.
        fs (int): Sampling rate in Hz.
        n_channels (int): Number of EEG channels.
        balance (bool): Whether to balance the dataset by repeating seizure segments.
        transform (callable, optional): Optional transform to be applied to the data.

    Attributes:
        parquet_files (list): List of ParquetFile objects.
        parquet_paths (list): List of paths to the Parquet files.
        window_size_sec (float): Size of the sliding window in seconds.
        stride_sec (float): Stride of the seizure sliding window in seconds.
        fs (int): Sampling rate in Hz.
        n_channels (int): Number of EEG channels.
        group_size (int): Size of each row group in seconds.
        transform (callable, optional): Optional transform to be applied to the data.
        metadata (dict): Dictionary containing metadata for each Parquet file.
        index_map (list): List of tuples representing the index mapping.

    Methods:
        load_metadata(): Loads metadata for each Parquet file.
        build_index_map(): Builds the index mapping based on the metadata.
        __len__(): Returns the length of the dataset.
        __getitem__(index): Returns a tuple containing the data and label for the given index.
    """

    def __init__(
        self,
        parquet_files,
        window_size_sec=4,
        stride_sec=0.25,
        group_size=512,  # Depends on the parquet files
        fs=256,  # Sampling rate
        n_channels=18,  # Number of channels
        mode="train",
        balance=True,
        val_ratio=0.2,
        transform=None,
    ):
        assert mode in [
            "train",
            "test",
        ], "Mode must be either 'train' or 'test'"
        if mode == "test":
            assert (
                val_ratio == 1.0
            ), "Validation ratio should be 1.0 in test mode"
            assert balance == False, "Balance should be False in test mode"

        self.parquet_paths = parquet_files
        self.window_size_sec = window_size_sec
        # in training mode the stride is 0.25, in test mode it is 1.0
        self.stride_sec_train = stride_sec
        self.stride_sec_test = 1.0
        self.fs = fs
        self.n_channels = n_channels
        self.group_size = group_size
        self.mode = mode
        self.balance = balance
        self.val_ratio = val_ratio
        self.transform = transform
        self.file_seg_info = self.load_metadata()
        if mode == "train" and val_ratio > 0:
            self.train_info, self.val_info = self.split_segments(val_ratio)
        else:
            self.val_info = self.file_seg_info

        self.index_map, self.train_len = self.build_index_map()

    def load_metadata(self):
        file_seg_info = []
        for parquet_path in self.parquet_paths:
            # Construct the path to the metadata JSON file
            meta_data_file = parquet_path.replace(".parquet", "_meta.json")

            # Check if the metadata file exists
            if os.path.exists(meta_data_file):
                pq_file = pq.ParquetFile(parquet_path)
                # Load the metadata from the JSON file
                with open(meta_data_file, "r") as f:
                    meta_data = json.load(f)
                    # metadata[parquet_path] = meta_data["segments"]
                    for segment in meta_data["segments"]:
                        # file_seg_info.append((pq_file, segment))
                        file_seg_info.append((parquet_path, segment, pq_file))
            else:
                raise FileNotFoundError(
                    f"Metadata file not found for {parquet_path}"
                )

        return file_seg_info

    def split_segments(self, val_ratio):
        seizure_segments = []
        non_seizure_segments = []
        for file_path, segment, file in self.file_seg_info:
            if segment["label"] != 0:
                seizure_segments.append((file_path, segment, file))
            else:
                non_seizure_segments.append((file_path, segment, file))
        # Shuffle seizure and non-seizure segments independently
        np.random.shuffle(seizure_segments)
        np.random.shuffle(non_seizure_segments)

        # Split seizure and non-seizure segments for validation based on val_ratio
        num_val_seizures = int(len(seizure_segments) * val_ratio)
        num_val_non_seizures = int(len(non_seizure_segments) * val_ratio)

        val_segments = (
            seizure_segments[:num_val_seizures]
            + non_seizure_segments[:num_val_non_seizures]
        )
        train_segments = (
            seizure_segments[num_val_seizures:]
            + non_seizure_segments[num_val_non_seizures:]
        )

        val_segments = sorted(
            val_segments, key=lambda x: (x[0], x[1]["start"])
        )
        return train_segments, val_segments

    def build_index_map_test(self):
        # this is used for validation and test set
        index_map = []
        for i, (file_path, segment, file) in enumerate(self.val_info):
            segment_start = segment["start"]
            segment_end = segment["end"]
            label = segment["label"]

            current_time = segment_start
            while current_time + self.window_size_sec <= segment_end:
                index_map.append((file, current_time, label))
                current_time += self.stride_sec_test
            # Handling intera segment data
            if i < len(self.val_info) - 1:
                next_file_path, next_segment, _ = self.val_info[i + 1]
                if next_file_path == file_path:
                    next_segment_start = next_segment["start"]
                    if next_segment_start == segment_end:
                        for i in range(1, self.window_size_sec):
                            if i <= self.window_size_sec / 2:
                                label = segment["label"]
                            else:
                                label = next_segment["label"]
                            index_map.append(
                                (
                                    file,
                                    segment_end - self.window_size_sec + i,
                                    label,
                                )
                            )
        return index_map

    def build_index_map_train(self):
        # this is used for training set
        index_map = []
        seizure_indices = []
        non_seizure_indices = []
        for file_path, segment, file in self.train_info:
            segment_start = segment["start"]
            segment_end = segment["end"]
            label = segment["label"]

            if label != 0:  # Assuming non-zero labels indicate seizure
                current_time = segment_start
                while current_time + self.window_size_sec <= segment_end:
                    seizure_indices.append((file, current_time, label))
                    current_time += self.stride_sec_train
            else:  # Non-seizure segments
                current_time = segment_start
                while current_time + self.window_size_sec <= segment_end:
                    non_seizure_indices.append((file, current_time, label))
                    current_time += self.window_size_sec

        assert len(seizure_indices) != 0, "No seizure for this patient."
        if self.balance:
            # Calculate the number of repetitions needed to balance the dataset
            num_seizures = len(seizure_indices)
            num_non_seizures = len(non_seizure_indices)

            if num_seizures < num_non_seizures:
                # Repeat seizure indices to match the number of non-seizures
                repetitions = (num_non_seizures // num_seizures) + 1
                seizure_indices = seizure_indices * repetitions
                seizure_indices = seizure_indices[
                    :num_non_seizures
                ]  # Trim to match exactly

        # Combine seizure and non-seizure indices
        index_map = seizure_indices + non_seizure_indices

        # Shuffle the index_map to mix seizure and non-seizure segments
        np.random.shuffle(index_map)

        return index_map

    def build_index_map(self):
        train_map = None
        val_map = None
        if self.val_ratio > 0.0:  # for test and validation
            val_map = self.build_index_map_test()

        if self.mode == "train":
            train_map = self.build_index_map_train()

        train_len = len(train_map) if train_map is not None else 0
        if train_map and val_map:
            index_map = train_map + val_map
        elif train_map:
            index_map = train_map
        else:
            index_map = val_map
        return index_map, train_len

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        # file_path, start_time, label = self.index_map[index]
        pq_file, start_time, label = self.index_map[index]

        # Initialize the ParquetFile object within __getitem__ to ensure thread safety
        # pq_file = pq.ParquetFile(file_path)

        # Determine the start index in seconds
        start_sec = int(start_time)
        offset_within_sec = start_time - start_sec

        # Calculate the row group index and the local row index within the row group
        row_group_idx = start_sec // self.group_size
        local_idx = start_sec % self.group_size

        # Load the specific row group
        row_group = pq_file.read_row_group(row_group_idx, columns=["data"])
        df = row_group.to_pandas()

        # Check if we need data from the next row group
        window_size_samples = self.window_size_sec
        end_idx = local_idx + window_size_samples + 1

        if end_idx > len(df) and row_group_idx + 1 < pq_file.num_row_groups:
            # Load the next row group
            next_row_group = pq_file.read_row_group(
                row_group_idx + 1, columns=["data"]
            )
            next_df = next_row_group.to_pandas()

            # Concatenate the current and next row groups
            df = pd.concat([df, next_df], ignore_index=True)
        # Now, ensure end_idx is within the bounds of the concatenated DataFrame
        # end_idx = min(end_idx, len(df))

        # Load the data for the relevant seconds
        flat_data = np.array(df["data"].iloc[local_idx:end_idx].to_list())

        # Reshape the data back to (window_size_samples * fs, n_channels)
        reshaped_data = flat_data.reshape(-1, self.n_channels)

        # If the window spans across two seconds, handle sub-second offset
        if offset_within_sec > 0:
            start_idx = int(offset_within_sec * self.fs)
            end_idx = start_idx + int(self.window_size_sec * self.fs)

            reshaped_data = reshaped_data[start_idx:end_idx]
        else:
            # If no sub-second offset, simply slice the window
            reshaped_data = reshaped_data[: self.window_size_sec * self.fs]

        # Apply transformation if needed
        if self.transform:
            reshaped_data = self.transform(reshaped_data)

        # Permute the data to (n_channels, window_size_samples * fs)
        # for model compatibility
        reshaped_data = np.transpose(reshaped_data, (1, 0))

        return torch.tensor(reshaped_data, dtype=torch.float32), torch.tensor(
            label, dtype=torch.long
        )

    def split_dataset(self):
        """
        Splits the dataset into a training dataset and a validation dataset.

        Returns:
            train_dataset (Subset): The training dataset.
            val_dataset (Subset): The validation dataset.
        """
        train_dataset = Subset(self, list(range(self.train_len)))
        val_dataset = Subset(
            self, list(range(self.train_len, len(self.index_map)))
        )

        return train_dataset, val_dataset


# %%
def test_case():

    # Step 1: Create a dummy array of shape (4, 2)
    dummy_array = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])

    print("Original dummy array (4, 2):")
    print(dummy_array)

    # Step 2: Flatten the array to shape (8,)
    flattened_array = dummy_array.flatten()
    print("\nFlattened array (8,):")
    print(flattened_array)

    # Step 3: Concatenate 5 of these flattened arrays
    concatenated_array = np.concatenate([flattened_array] * 5)
    print("\nConcatenated flattened arrays (40,):")
    print(concatenated_array)

    # Step 4: Reshape the concatenated array back to shape (-1, 2)
    reshaped_array = concatenated_array.reshape(-1, 2)
    print("\nReshaped array (20, 2):")
    print(reshaped_array)


# %%
if __name__ == "__main__":
    test_case()
