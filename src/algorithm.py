from abc import ABC, abstractmethod
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from src.memory import MemoryManager, MemoryManagerDouble
from src.utils import fine_tune


class Algorithm(ABC):
    def __init__(self, opt, model, mem_manager=MemoryManager):
        self.model = model
        self.device = opt.device
        self.memory = mem_manager(
            max_cap=opt.mem_cap,
            logger=opt.logger,
            new_old_ratio=opt.mem_new_old_ratio,
        )
        self.samples_seen = 0  # To track how many samples have been processed
        self.logger = opt.logger
        self.data_stream = opt.data_stream
        self.checkpoint_dir = opt.checkpoint_dir
        self.over_sample_stride = opt.over_sample_stride

    @abstractmethod
    def process_new_data(self, idx, sample):
        """
        Process new incoming data.
        Args:
            sample (dict): The new data sample (e.g., features and labels).
        """
        pass

    def update_model(self):
        """
        Perform the model update using data stored in memory.
        """
        self.logger.info(f"Updating model with {self.memory.usage} samples.")

        # Prepare for model fine-tuning or training
        train_loader, val_loader = self.prepare_dataloaders()

        # assert there is a data with label 1
        assert (
            len([x for x in train_loader.dataset if x[1] == 1]) > 0
        ), "No seizure data in train set."
        # Fine-tuning
        criterion = torch.nn.CrossEntropyLoss()
        criterion.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10, verbose=True
        )

        model_state = fine_tune(
            train_loader=train_loader,
            val_loader=val_loader,
            model=self.model,
            epochs=100,
            criterion=criterion,
            optimizer=optimizer,
            patience=15,
            device=self.device,
            logger=self.logger,
            scheduler=scheduler,
        )

        # Load the best model state
        self.model.load_state_dict(model_state["state_dict"])

        # Storing the model state
        model_address = os.path.join(
            self.checkpoint_dir, f"model_{self.samples_seen}.pth"
        )

        torch.save(model_state, model_address)
        self.logger.info(f"Model saved at model_{self.samples_seen}.pth.")

    def dev_get_memory_data(self):
        """
        Get the data from the memory.
        """
        sei_data, nonsei_data = self.memory.get_data()
        return sei_data, nonsei_data

    def prepare_dataloaders(self):
        """
        Prepare data loaders for training.
        """
        # Retrieve the data from memory
        sei_info, nonsei_info = self.memory.get_data()
        print(len(sei_info), len(nonsei_info))
        # Train and validation split
        train_sei = int(len(sei_info) * 0.8)
        train_nonsei = int(len(nonsei_info) * 0.8)

        # Shuffle the data
        np.random.shuffle(sei_info)
        np.random.shuffle(nonsei_info)

        # Splitting the data
        train_sei_info = sei_info[:train_sei]
        val_sei_info = sei_info[train_sei:]
        train_nonsei_info = nonsei_info[:train_nonsei]
        val_nonsei_info = nonsei_info[train_nonsei:]

        # oversampling seizure data if they are adjascent (with same file name)
        # sorting seizure data by start time
        # sample -> idx, (data, label), info
        train_sei_info = sorted(
            train_sei_info, key=lambda x: x[2]["start_time"]
        )
        train_sei_data = [x[1][0] for x in train_sei_info]
        train_sei_labels = [x[1][1] for x in train_sei_info]
        if self.over_sample_stride is not None:
            for i in range(len(train_sei_info) - 1):
                if (
                    train_sei_info[i][2]["end_time"]
                    == train_sei_info[i + 1][2]["start_time"]
                ):  # if they are adjascent
                    concat = np.concatenate(
                        (train_sei_data[i], train_sei_data[i + 1]), axis=1
                    )
                    assert concat.shape[1] == 2 * train_sei_data[i].shape[1]

                    stride = self.over_sample_stride
                    window = train_sei_data[i].shape[1]
                    for st_win in range(stride, window, stride):
                        train_sei_data.append(
                            concat[:, st_win : st_win + window]
                        )
                        train_sei_labels.append(train_sei_labels[i])
                    #

        # Setting up the rest data and label
        train_sei_data = np.stack(train_sei_data)
        train_sei_labels = np.array(train_sei_labels)
        train_nonsei_data = np.stack([x[1][0] for x in train_nonsei_info])
        train_nonsei_labels = np.array([x[1][1] for x in train_nonsei_info])
        val_sei_data = np.stack([x[1][0] for x in val_sei_info])
        val_sei_labels = np.array([x[1][1] for x in val_sei_info])
        val_nonsei_data = np.stack([x[1][0] for x in val_nonsei_info])
        val_nonsei_labels = np.array([x[1][1] for x in val_nonsei_info])

        # Balancing train seizure and non-seizure data by repeating the seizures
        # if necessary
        if len(train_sei_data) < len(train_nonsei_data):
            n_repeats = len(train_nonsei_data) // len(train_sei_data)
            n_extra = len(train_nonsei_data) % len(train_sei_data)
            train_sei_data = np.concatenate(
                [train_sei_data] * n_repeats + [train_sei_data[:n_extra]]
            )
            train_sei_labels = np.concatenate(
                [train_sei_labels] * n_repeats + [train_sei_labels[:n_extra]]
            )
        # Print the data shape
        print(
            f"Train seizure data shape: {train_sei_data.shape}, Train non-seizure data shape: {train_nonsei_data.shape}"
        )
        print(
            f"Val seizure data shape: {val_sei_data.shape}, Val non-seizure data shape: {val_nonsei_data.shape}"
        )
        # Making train and validation dataloaders
        train_data = np.concatenate([train_sei_data, train_nonsei_data])
        train_labels = np.concatenate([train_sei_labels, train_nonsei_labels])
        val_data = np.concatenate([val_sei_data, val_nonsei_data])
        val_labels = np.concatenate([val_sei_labels, val_nonsei_labels])

        # Converting to tensor
        train_data = torch.from_numpy(train_data).float()
        train_labels = torch.from_numpy(train_labels).long()
        val_data = torch.from_numpy(val_data).float()
        val_labels = torch.from_numpy(val_labels).long()

        train_loader = DataLoader(
            list(zip(train_data, train_labels)), batch_size=128, shuffle=True
        )
        val_loader = DataLoader(
            list(zip(val_data, val_labels)), batch_size=128, shuffle=False
        )

        return train_loader, val_loader

    def compute_entropy_for_sample(self, data):
        """
        Computes the entropy for a single sample, where the model calculates the logits
        and the entropy is computed from the softmax probabilities.

        Args:
            opt: Object that holds configuration (e.g., device).
            model: PyTorch model used to compute the logits.
            data (numpy.ndarray): Input data for a single sample (e.g., features).

        Returns:
            float: The entropy of the softmax probabilities.
        """

        def entropy(probabilities):
            """Calculate the entropy of the probability distribution, avoiding log(0) issues."""
            epsilon = 1e-10
            probabilities = np.clip(
                probabilities, epsilon, 1.0
            )  # Avoid log(0)
            return -np.sum(probabilities * np.log(probabilities))

        def softmax(logits):
            """Compute the softmax of the logits in a numerically stable way."""
            shift_logits = logits - np.max(logits)
            exps = np.exp(shift_logits)
            return exps / np.sum(exps)

        # Convert the input data to a PyTorch tensor and move to the appropriate device
        input_tensor = (
            torch.from_numpy(data).float().to(self.device).unsqueeze(0)
        )  # Adding batch dimension

        # Ensure the model is in evaluation mode
        self.model.eval()

        # Compute the logits (model output before softmax)
        with torch.no_grad():
            logits = (
                self.model(input_tensor).cpu().numpy()
            )  # Move to CPU if necessary

        # Compute softmax probabilities from logits
        probabilities = softmax(logits[0])  # Remove the batch dimension

        # Compute entropy of the probability distribution
        return entropy(probabilities), np.argmax(probabilities)


class EpiSMART(Algorithm):
    def __init__(self, opt, model):
        super().__init__(opt, model)
        self.first_update = False
        self.first_update_threshold = opt.first_update_thresh
        self.ent_thresh = opt.ent_thresh
        # Updating
        self.high_events = 0
        self.min_high_entropy_events = opt.ent_cnt_thresh
        # Neighboorhood
        self.neigh_remain = 0
        self.sample_neighborhood = opt.sample_neighborhood
        self.add_seizure = opt.add_seizure_samples
        self.do_first_update = opt.do_first_update
        # If there is no update interval, set it to the first update threshold
        if not hasattr(opt, "min_update_interval"):
            opt.min_update_interval = -1
        else:
            self.min_update_interval = opt.min_update_interval
        self.last_update = 0

    def process_new_data(self, sample):
        assert sample[0] == self.samples_seen, "Index mismatch."
        self.samples_seen += 1
        # Add the sample to memory (this could be seizure or non-seizure)
        if not self.first_update:

            if self.samples_seen < self.first_update_threshold:
                # if self.samples_seen % 4 == 0:
                self.memory.add_sample(sample)
                if not self.do_first_update:
                    entropy, _ = self.compute_entropy_for_sample(sample[1][0])
                    if entropy > self.ent_thresh:
                        self.logger.info(
                            f"Added sample at index {sample[0]} with entropy {entropy:.3f}."
                        )
                        self.high_events += 1

            if self.samples_seen == self.first_update_threshold:
                if self.do_first_update:
                    self.logger.info(
                        "**** First update threshold reached, updating model."
                    )
                    self.update_model()
                    self.last_update = self.samples_seen
                else:
                    if self.high_events >= self.min_high_entropy_events:
                        self.logger.info(
                            "**** High entropy event threshold reached, updating model."
                        )
                        self.update_model()
                        self.last_update = self.samples_seen
                        self.high_events = 0
                self.first_update = True
            return

        # Note: memory add sample does not store repeated samples

        # Check if still we need to add more samples because of neighborhood
        if self.neigh_remain > 0:
            self.memory.add_sample(sample)
            self.neigh_remain -= 1
            self.logger.info(
                f"Added neighborhood sample at index {sample[0]}."
            )

        # Checking the sample to have high entropy
        entropy, label = self.compute_entropy_for_sample(sample[1][0])
        if entropy > self.ent_thresh or (label == 1 and self.add_seizure):
            idx = sample[0]
            self.memory.add_sample(sample)
            self.logger.info(
                f"High entropy sample at index {idx} with entropy {entropy:.3e}."
            )
            # adding negihboorhood
            if self.sample_neighborhood > 0:
                for _id in range(idx - self.sample_neighborhood // 2, idx):
                    sample = self.data_stream[_id]
                    self.memory.add_sample(sample)
                    self.neigh_remain = self.sample_neighborhood // 2
                self.logger.info(
                    f"Added {self.sample_neighborhood // 2} history neighborhood for sample at index {idx}."
                )
            self.high_events += 1

        if self.samples_seen - self.last_update > self.min_update_interval:
            if self.high_events >= self.min_high_entropy_events:
                self.logger.info(
                    "**** High entropy event threshold reached, updating model."
                )
                self.update_model()
                self.last_update = self.samples_seen
                self.high_events = 0


class UpdateRandom(Algorithm):
    def __init__(self, opt, model):
        super().__init__(opt, model)
        self.first_update = False
        self.update_prob = opt.update_prob
        self.sample_prob = opt.sample_prob
        self.first_update_threshold = opt.first_update_thresh
        self.last_sample = 0
        self.high_events = 0
        self.add_seizure = opt.add_seizure_samples

        assert opt.do_first_update, "First update is not enabled."

    def process_new_data(self, sample):
        assert sample[0] == self.samples_seen, "Index mismatch."
        self.samples_seen += 1
        # Add the sample to memory (this could be seizure or non-seizure)
        if not self.first_update:

            if self.samples_seen < self.first_update_threshold:
                # if self.samples_seen % 4 == 0:
                self.memory.add_sample(sample)

            if self.samples_seen == self.first_update_threshold:
                self.logger.info(
                    "**** First update threshold reached, updating model."
                )
                self.update_model()
                self.last_update = self.samples_seen
                self.first_update = True
            return

        # Note: memory add sample does not store repeated samples

        mem_prob = np.random.rand()
        _, label = self.compute_entropy_for_sample(sample[1][0])
        if mem_prob < self.sample_prob or (label == 1 and self.add_seizure):
            self.memory.add_sample(sample)

            idx = sample[0]

            self.logger.info(f"random sample at index {idx}.")
            self.high_events += 1

        update_prob = np.random.rand()
        if update_prob < self.update_prob:
            self.logger.info(
                f"**** Random update - with {self.high_events} samples."
            )
            self.update_model()
            self.last_update = self.samples_seen
            self.high_events = 0


class UpdateEveryHour(Algorithm):
    def __init__(self, opt, model):
        super().__init__(opt, model, mem_manager=MemoryManagerDouble)
        self.update_interval = opt.update_interval
        self.last_sample = 0

    def process_new_data(self, sample):
        self.memory.add_sample(sample)
        self.last_sample += 1
        self.samples_seen += 1
        if self.last_sample == self.update_interval:
            self.update_model()
            self.logger.info("**** Model updated.")
            self.last_sample = 0
            self.memory.move2buffer()
