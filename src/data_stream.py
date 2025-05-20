# %%
import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
import pyarrow.parquet as pq


# %%
class DataStream(Dataset):

    def __init__(
        self,
        parquet_file,
        window_size_sec=4,
        stride_sec=0.25,
        group_size=512,  # Depends on the parquet files
        fs=256,  # Sampling rate
        n_channels=18,  # Number of channels
        mode="test",
        balance=False,
        val_ratio=1.0,
        transform=None,
        first_sei_seg=True,
        test_stride=None,
        first_update=900,
        convert_order=False,
    ):
        assert mode == "test", "Only test mode is supported for now"
        # assert mode in [
        #     "train",
        #     "test",
        # ], "Mode must be either 'train' or 'test'"
        if mode == "test":
            assert (
                val_ratio == 1.0
            ), "Validation ratio should be 1.0 in test mode"
            assert balance == False, "Balance should be False in test mode"

        self.parquet_path = parquet_file
        self.window_size_sec = window_size_sec
        # in training mode the stride is 0.25, in test mode it is 1.0
        self.stride_sec_train = stride_sec
        assert (
            type(test_stride) is int or test_stride is None
        ), "test_stride should be an integer"
        self.stride_sec_test = 4 if test_stride is None else test_stride
        self.fs = fs
        self.n_channels = n_channels
        self.group_size = group_size
        self.mode = mode
        self.balance = balance
        self.val_ratio = val_ratio
        self.transform = transform
        self.first_update = first_update
        self.segments = self.load_metadata()
        self.first_sei_seg = first_sei_seg
        if mode == "train" and val_ratio > 0:
            self.train_info, self.val_info = self.split_segments(val_ratio)
        else:
            self.val_info = self.segments

        if first_sei_seg:
            self.segments = self.update_seg_seizure()
        self.index_map, self.train_len = self.build_index_map()
        if isinstance(self.parquet_path, list):
            self.data = pd.concat(
                [pd.read_parquet(parquet)["data"] for parquet in parquet_file],
                ignore_index=True,
            )
        else:
            self.data = pd.read_parquet(parquet_file)["data"]
        self.convert_order = (
            self.get_conversion_order() if convert_order else None
        )
        self.idx = 0

    # def update_seg_seizure(self):
    #     # Update the first segment to be seizure
    #     segments = self.segments
    #     # finding the first segment with seizure
    #     for segment in segments:
    #         if segment["label"] != 0:
    #             break
    #     # Bringing the first segment to the beginning
    #     segments.remove(segment)
    #     segments.insert(0, segment)
    #     return segments
    @staticmethod
    def get_conversion_order():
        # Your default labels
        default_labels = [
            "Fp1-F3",
            "F3-C3",
            "C3-P3",
            "P3-O1",
            "Fp1-F7",
            "F7-T3",
            "T3-T5",
            "T5-O1",
            "Fz-Cz",
            "Cz-Pz",
            "Fp2-F4",
            "F4-C4",
            "C4-P4",
            "P4-O2",
            "Fp2-F8",
            "F8-T4",
            "T4-T6",
            "T6-O2",
        ]

        # Adjust the labels to match the new order
        def adjust_label(label):
            mapping = {"T3": "T7", "T5": "P7", "T4": "T8", "T6": "P8"}
            for old, new in mapping.items():
                label = label.replace(old, new)
            return label.upper()

        adjusted_default_labels = [
            adjust_label(label) for label in default_labels
        ]

        # New order labels
        new_order_labels = [
            "FP1-F7",
            "F7-T7",
            "T7-P7",
            "P7-O1",
            "FP1-F3",
            "F3-C3",
            "C3-P3",
            "P3-O1",
            "FP2-F4",
            "F4-C4",
            "C4-P4",
            "P4-O2",
            "FP2-F8",
            "F8-T8",
            "T8-P8",
            "P8-O2",
            "FZ-CZ",
            "CZ-PZ",
        ]

        # Create a mapping from labels to indices
        label_to_index = {
            label: idx for idx, label in enumerate(adjusted_default_labels)
        }

        # Get the indices for the new order
        new_order_indices = [
            label_to_index[label] for label in new_order_labels
        ]
        return new_order_indices

    def update_seg_seizure(self):
        # Update the first segment to be seizure
        segments = self.segments
        # Checking if in the first segments to 1 hour there is no seizure
        seizure = False
        duration = 0
        for segment in segments:
            duration += segment["end"] - segment["start"]
            if duration > self.first_update * self.window_size_sec:
                break
            if segment["label"] != 0:
                seizure = True
                break
        if seizure:
            print("Seizure found in the first hour")
            return segments

        # finding the first segment with seizure
        for segment in segments:
            if segment["label"] != 0:
                break
        all_seg = []
        for i in range(len(segments)):
            if segments[i]["bids_name"] == segment["bids_name"]:
                all_seg.append(segments[i])
        all_seg.sort(key=lambda x: x["start"])
        # removing the segment if it causes the first hour to be non-seizure
        for segment in all_seg:
            if segment["label"] != 0:
                break  # seizure seen
            if (
                segment["end"] - segment["start"]
                > self.first_update * self.window_size_sec
            ):
                print(
                    f"keepin the segment with duration {segment['end'] - segment['start']}"
                )
                all_seg.remove(segment)

        # reversing order
        all_seg.reverse()
        # Bringing the first segment to the beginning
        for segment in all_seg:
            segments.remove(segment)
            segments.insert(0, segment)
        return segments

    def load_metadata(self):
        if isinstance(self.parquet_path, list):
            segments = list()
            general_cnt = 0
            for parquet_file in self.parquet_path:
                meta_data_file = parquet_file.replace(".parquet", "_meta.json")
                if os.path.exists(meta_data_file):
                    with open(meta_data_file, "r") as f:
                        meta_data = json.load(f)
                        seg = meta_data["segments"]
                else:
                    raise FileNotFoundError(
                        f"Metadata file not found for {parquet_file}"
                    )
                for _seg in seg:
                    _seg["start"] += general_cnt
                    _seg["end"] += general_cnt
                general_cnt = seg[-1]["end"]
                segments.extend(seg)
        else:
            # Construct the path to the metadata JSON file
            meta_data_file = self.parquet_path.replace(
                ".parquet", "_meta.json"
            )

            # Check if the metadata file exists
            if os.path.exists(meta_data_file):
                # Load the metadata from the JSON file
                with open(meta_data_file, "r") as f:
                    meta_data = json.load(f)
                    # metadata[parquet_path] = meta_data["segments"]
                    segments = meta_data["segments"]
            else:
                raise FileNotFoundError(
                    f"Metadata file not found for {self.parquet_path}"
                )

        return segments

    def split_segments(self, val_ratio):
        pass

    #     seizure_segments = []
    #     non_seizure_segments = []
    #     for file_path, segment, file in self.file_seg_info:
    #         if segment["label"] != 0:
    #             seizure_segments.append((file_path, segment, file))
    #         else:
    #             non_seizure_segments.append((file_path, segment, file))
    #     # Shuffle seizure and non-seizure segments independently
    #     np.random.shuffle(seizure_segments)
    #     np.random.shuffle(non_seizure_segments)

    #     # Split seizure and non-seizure segments for validation based on val_ratio
    #     num_val_seizures = int(len(seizure_segments) * val_ratio)
    #     num_val_non_seizures = int(len(non_seizure_segments) * val_ratio)

    #     val_segments = (
    #         seizure_segments[:num_val_seizures]
    #         + non_seizure_segments[:num_val_non_seizures]
    #     )
    #     train_segments = (
    #         seizure_segments[num_val_seizures:]
    #         + non_seizure_segments[num_val_non_seizures:]
    #     )

    #     val_segments = sorted(
    #         val_segments, key=lambda x: (x[0], x[1]["start"])
    #     )
    #     return train_segments, val_segments

    def build_index_map_test(self):
        # this is used for validation and test set
        # Also adding an segment id to the index map
        index_map = []
        segment_id = 0
        first_segment_bias = 1 if self.first_sei_seg else 0
        for i, segment in enumerate(self.val_info):
            segment_start = segment["start"]
            segment_end = segment["end"]
            label = segment["label"]

            current_time = segment_start
            if current_time + self.window_size_sec > segment_end:
                continue

            while current_time + self.window_size_sec <= segment_end:
                index_map.append((current_time, label, segment_id))
                current_time += self.stride_sec_test
            # Handling intera segment data
            if i < len(self.val_info) - 1:
                next_segment = self.val_info[i + 1]
                next_segment_start = next_segment["start"]
                if (
                    segment["bids_name"] == next_segment["bids_name"]
                    and next_segment_start == segment_end
                ):
                    for i in range(self.stride_sec_test, self.window_size_sec):
                        if i <= self.window_size_sec / 2:
                            label = segment["label"]
                        else:
                            label = next_segment["label"]
                        index_map.append(
                            (
                                segment_end - self.window_size_sec + i,
                                label,
                                segment_id,
                            )
                        )
                    continue  # The segment ID should not be incremented
            # First seizure segment is stiched to the next segment
            if first_segment_bias:
                first_segment_bias = 0
                continue
            segment_id += 1
        return index_map

    def build_index_map_train(self):
        pass
        # # this is used for training set
        # index_map = []
        # seizure_indices = []
        # non_seizure_indices = []
        # for file_path, segment, file in self.train_info:
        #     segment_start = segment["start"]
        #     segment_end = segment["end"]
        #     label = segment["label"]

        #     if label != 0:  # Assuming non-zero labels indicate seizure
        #         current_time = segment_start
        #         while current_time + self.window_size_sec <= segment_end:
        #             seizure_indices.append((file, current_time, label))
        #             current_time += self.stride_sec_train
        #     else:  # Non-seizure segments
        #         current_time = segment_start
        #         while current_time + self.window_size_sec <= segment_end:
        #             non_seizure_indices.append((file, current_time, label))
        #             current_time += self.window_size_sec

        # assert len(seizure_indices) != 0, "No seizure for this patient."
        # if self.balance:
        #     # Calculate the number of repetitions needed to balance the dataset
        #     num_seizures = len(seizure_indices)
        #     num_non_seizures = len(non_seizure_indices)

        #     if num_seizures < num_non_seizures:
        #         # Repeat seizure indices to match the number of non-seizures
        #         repetitions = (num_non_seizures // num_seizures) + 1
        #         seizure_indices = seizure_indices * repetitions
        #         seizure_indices = seizure_indices[
        #             :num_non_seizures
        #         ]  # Trim to match exactly

        # # Combine seizure and non-seizure indices
        # index_map = seizure_indices + non_seizure_indices

        # # Shuffle the index_map to mix seizure and non-seizure segments
        # np.random.shuffle(index_map)

        # return index_map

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
        start_time, label, segment_id = self.index_map[index]

        # Determine the start index in seconds
        start_sec = int(start_time)
        offset_within_sec = start_time - start_sec

        # Check if we need data from the next row group
        window_size_samples = self.window_size_sec
        end_idx = start_sec + window_size_samples + 1

        # Load the data for the relevant seconds
        flat_data = np.vstack(self.data.iloc[start_sec:end_idx].values)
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
        if self.convert_order:
            reshaped_data = reshaped_data[self.convert_order]
        info = {
            "start_time": int(self.index_map[index][0]),
            "end_time": int(self.index_map[index][0] + self.window_size_sec),
            "segment_id": segment_id,
        }
        return index, (reshaped_data, label), info

    def get_next_sample(self):
        """
        Get the next sample from the data stream.

        Returns:
            sample (np.ndarray): The next sample from the data stream.
        """
        if self.idx >= len(self.index_map):
            raise StopIteration("End of data stream.")

        sample = self.__getitem__(self.idx)

        self.idx += 1
        return sample

    def reset(self):
        """
        Reset the data stream to the beginning.
        """
        self.idx = 0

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


# # %%
# test_subject = 420
# parq_dir = os.path.join("/ssdscrap/ashahbaz/parquet/TUH/", f"{test_subject}")
# # Getting Json files
# json_files = sorted([f for f in os.listdir(parq_dir) if f.endswith(".json")])
# test_parq = sorted([f for f in os.listdir(parq_dir) if f.endswith(".parquet")])
# json_files = [os.path.join(parq_dir, json) for json in json_files]
# test_parq = [os.path.join(parq_dir, parq) for parq in test_parq]

# # %%
# data_stream_tuh = DataStream(test_parq)
# # %%
# test_parq = os.path.join(
#     "/ssdscrap/ashahbaz/parquet/CHBMIT/", "01", "01.parquet"
# )
# data_stream = DataStream(
#     test_parq,
# )
# # %%
