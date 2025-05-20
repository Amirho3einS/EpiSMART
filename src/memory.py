import numpy as np

# TODO
# Store the indices.
#   Add new samples, check the indices.


class MemoryManager:
    def __init__(self, max_cap, logger, new_old_ratio=0.2):
        """
        Initialize the memory manager for seizure and non-seizure data.
        Args:
            max_cap (int): Maximum capacity of memory.
            device (str): Device for computations.
        """
        self.max_cap = max_cap
        self.sei_mem = self.Memory(
            cap=max_cap // 2,
            logger=logger,
            new_old_ratio=new_old_ratio,
            label="sei",
        )
        self.nonsei_mem = self.Memory(
            cap=max_cap // 2,  # This value changes during get data
            logger=logger,
            new_old_ratio=new_old_ratio,
            label="nonsei",
        )
        self.logger = logger
        self.usage = 0  # Track total usage of memory

    def add_sample(self, sample):
        """
        Add a sample to the memory (either seizure or non-seizure).
        """
        # Sample -> idx, sample, info
        if sample[1][1] == 1:  # Seizure
            self.sei_mem.add_data(sample)
        else:  # Non-seizure
            self.nonsei_mem.add_data(sample)
        self.usage += 1

    def clear_memory(self):
        """Clear all memory after an update."""
        self.sei_mem.clear()
        self.nonsei_mem.clear()
        self.usage = 0

    def get_data(self):
        """
        Retrieve the seizure and non-seizure data from memory.
        """
        sei_data = self.sei_mem.get_all_data()
        self.nonsei_mem.set_cap(self.max_cap - len(sei_data))
        nonsei_data = self.nonsei_mem.get_all_data()
        return sei_data, nonsei_data

    class Memory:
        def __init__(self, cap, logger, label, new_old_ratio=0.2):
            """
            Memory class for storing data (seizure or non-seizure).
            Args:
                cap (int): Capacity of memory.
                device (str): Device for computations.
            """
            self.cap = cap
            self.new_data = []
            self.new_idxs = []
            self.old_data = []
            self.old_idxs = []
            self.logger = logger
            self.usage = 0
            self.label = label
            self.new_old_ratio = new_old_ratio
            self.max_old_data = int(cap * (1 - new_old_ratio))
            self.max_new_data = cap - self.max_old_data
            self.new_cnt = 0

        def add_data(self, sample):
            """
            Add a new sample to the memory.
            Args:
                sample (dict): Data sample (features, label, etc.).
            """
            # Checking for idx replication
            if sample[0] in self.new_idxs + self.old_idxs:
                # there is a corner case for neighboorhood data after update
                self.logger.info(
                    f"Index {sample[0]} already exists in memory."
                )
                return
            self.new_idxs.append(sample[0])
            self.new_data.append(sample)
            self.usage += 1
            self.new_cnt += 1

        def set_cap(self, cap):
            """
            Set the capacity of the memory.
            Args:
                cap (int): New capacity of the memory.
            """
            self.cap = cap
            self.max_old_data = int(cap * (1 - self.new_old_ratio))
            self.max_new_data = cap - self.max_old_data

        def get_all_data(self):
            """
            Get all stored data in the memory.
            """
            # Fixing the ratio of new and old data
            if self.usage > self.cap:
                # fixing th ratio for the old data
                old_data_len = len(self.old_data)
                new_data_len = len(self.new_data)

                if old_data_len > self.max_old_data:
                    # get random sub sampling old data
                    old_indices = np.random.choice(
                        old_data_len, self.max_old_data, replace=False
                    )
                    self.old_data = [self.old_data[i] for i in old_indices]
                    self.old_idxs = [self.old_idxs[i] for i in old_indices]
                    self.logger.info(
                        f"Mem-{self.label}: Removed {old_data_len - self.max_old_data} old data."
                    )
                if new_data_len > self.max_new_data:
                    # get random sub sampling new data
                    new_indices = np.random.choice(
                        new_data_len, self.max_new_data, replace=False
                    )
                    self.new_data = [self.new_data[i] for i in new_indices]
                    self.new_idxs = [self.new_idxs[i] for i in new_indices]
                    self.logger.info(
                        f"Mem-{self.label}: Removed {new_data_len - self.max_new_data} new data."
                    )

            self.old_data += self.new_data
            self.old_idxs += self.new_idxs
            self.new_data = []
            self.new_cnt = 0
            self.usage = len(self.old_data)

            return self.old_data

        def clear(self):
            """
            Clear all stored data in memory.
            """
            self.data = []
            self.usage = 0


class MemoryManagerDouble:
    """
    This is for every hour update and assumes we have a temporary memory for each hour.
    """

    def __init__(self, max_cap, logger, new_old_ratio=-1):
        """
        Initialize the memory manager for seizure and non-seizure data.
        Args:
            max_cap (int): Maximum capacity of memory.
            device (str): Device for computations.
        """
        self.max_cap = max_cap
        self.temp_sei = []
        self.temp_nonsei = []
        self.sei_mem = self.MemoryCHID(
            cap=max_cap // 2,
            logger=logger,
            label="sei",
            max_cap=max_cap,
        )
        self.nonsei_mem = self.MemoryCHID(
            cap=max_cap // 2,  # This value changes during get data
            logger=logger,
            label="nonsei",
            max_cap=max_cap,
        )
        self.logger = logger
        self.usage = 0  # Track total usage of memory

    def add_sample(self, sample):
        """
        Add a sample to the memory (either seizure or non-seizure).
        """
        # Sample -> idx, sample, info
        if sample[1][1] == 1:  # Seizure
            self.temp_sei.append(sample)
        else:  # Non-seizure
            self.temp_nonsei.append(sample)
        self.usage += 1

    def clear_memory(self):
        """Clear all memory after an update."""
        self.temp_sei = []
        self.temp_nonsei = []
        self.sei_mem.clear()
        self.nonsei_mem.clear()
        self.usage = 0

    def get_data(self):
        """
        Retrieve the seizure and non-seizure data from memory.
        """
        sei_data = self.sei_mem.get_all_data()
        nonsei_data = self.nonsei_mem.get_all_data()
        return sei_data + self.temp_sei, nonsei_data + self.temp_nonsei

    def move2buffer(self):
        """
        Compress the temporary memory to the main memory.
        """
        if len(self.temp_sei) != 0:
            self.sei_mem.add_data(self.temp_sei)
        else:
            self.logger.info(
                f"No seizure data in CH {self.nonsei_mem.num_ch+1}."
            )
        seiz_used = self.sei_mem.usage
        assert seiz_used <= self.max_cap // 2, "Seizure memory is full."
        self.nonsei_mem.set_cap(self.max_cap - seiz_used)
        self.nonsei_mem.add_data(self.temp_nonsei)
        self.temp_sei = []
        self.temp_nonsei = []
        self.logger.info(
            f"Temporary memory moved to Buffer for CH {self.nonsei_mem.num_ch}."
        )

    class MemoryCHID:
        def __init__(self, cap, logger, label, max_cap):
            """
            Memory class for storing data (seizure or non-seizure).
            Args:
                cap (int): Capacity of memory.
                device (str): Device for computations.
            """
            self.cap = cap
            self.data = [0] * max_cap
            self.ch_id_list = [max_cap] * max_cap
            self.logger = logger
            self.usage = 0
            self.label = label
            self.num_ch = 0
            self.max_cap = max_cap

        def add_data(self, samples):
            """
            Add a new sample to the memory.
            Args:
                sample (dict): Data sample (features, label, etc.).
            """
            self.num_ch += 1
            assert len(samples) <= self.max_cap, "Too many samples to add."
            if self.num_ch == 1:
                self.data[: len(samples)] = samples
                self.ch_id_list[: len(samples)] = [self.num_ch] * len(samples)
                self.usage += len(samples)
                return
            # Case of next chunks Checking for need for compression
            if self.usage + len(samples) > self.cap:
                cap_per_chunk = self.cap // self.num_ch
                self.shrink(cap_per_chunk)
            # Check for available space
            space = min(len(samples), self.cap - self.usage)
            # Shuffling the data
            indices = np.random.choice(len(samples), space, replace=False)
            self.data[self.usage : self.usage + space] = [
                samples[i] for i in indices
            ]
            self.ch_id_list[self.usage : self.usage + space] = [
                self.num_ch
            ] * space
            self.usage += space

        def shrink(self, cap_per_ch):
            """
            Shrink the memory by compressing segments of channel IDs.

            Args:
                cap_per_ch (int): The maximum number of data points to keep per channel.

            Returns:
                None
            """
            # Making segments of ch_ids
            segments = {}
            current_id = None
            segment_indices = []
            for idx, unique_id in enumerate(self.ch_id_list[: self.usage]):
                if unique_id != current_id:
                    if current_id is not None:
                        segments[current_id] = segment_indices
                    current_id = unique_id
                    segment_indices = [idx]
                else:
                    segment_indices.append(idx)
            # Add the last segment
            if current_id is not None:
                segments[current_id] = segment_indices

            # Compressing the segments
            usage = 0
            for unique_id, indices in segments.items():
                data_len = min(cap_per_ch, len(indices))
                sel_indices = np.random.choice(
                    len(indices), data_len, replace=False
                )

                final_ind = [indices[i] for i in sel_indices]
                self.data[usage:data_len] = [self.data[i] for i in final_ind]
                self.ch_id_list[usage:data_len] = [
                    self.ch_id_list[i] for i in final_ind
                ]
                usage += data_len
            self.usage = usage

        def set_cap(self, cap):
            """
            Set the capacity of the memory.
            Args:
                cap (int): New capacity of the memory.
            """
            self.cap = cap

        def get_all_data(self):
            """
            Get all stored data in the memory.
            """
            assert self.usage <= self.cap, "Memory is fulll."

            return self.data[: self.usage]

        def clear(self):
            """
            Clear all stored data in memory.
            """
            self.data = []
            self.usage = 0
