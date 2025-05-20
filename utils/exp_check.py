import os
from collections import deque
import argparse as ap


def main():
    parser = ap.ArgumentParser()
    parser.add_argument(
        "--logs_dir",
        type=str,
        default="logs/",
        help="Directory containing the lgos the bash scripts",
    )
    args = parser.parse_args()
    results_dir = args.results_dir
    f_counter = 0
    # Iterating on all of the files in the logs directory and subfolders finishing with .log
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            if file.endswith(".log"):
                log_file_path = os.path.join(root, file)
                # Function to get the last non-empty line of the log file
                with open(log_file_path, "r") as f:
                    lines = deque(f, maxlen=10)
                    lines = [line.rstrip() for line in lines if line.strip()]
                    if lines:
                        last_line = lines[-1]
                        if "Completed" in last_line:
                            f_counter += 1
                            continue
                print(f"{log_file_path} is not done yet")

    print(f"Total number of finished files: {f_counter}")


if __name__ == "__main__":
    main()
