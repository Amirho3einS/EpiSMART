import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from scipy.signal import medfilt
from sklearn.metrics import confusion_matrix
from timescoring.annotations import Annotation
from timescoring import scoring
import re
from tqdm import tqdm
import warnings
import argparse as ap
from datetime import datetime

warnings.filterwarnings("ignore")

# default parameter to consider for smoothing the lables
FILTER_SIZE = 11
# %%


def calc_labels_update(logs_dir, csv_dir):
    # Getting Length of data
    df = pd.read_csv(csv_dir)
    duration = df["end"].values[-1]
    # print(f"Duration: {duration}")
    if csv_dir.endswith("_900.csv"):
        return (900) * 4 / duration, 900 * 4 / duration
    # Initialize the set of indices in memory and total count
    memory_indices = set()
    total_count = 0
    num_updates = 0
    # Regular expressions for different log patterns
    regex_patterns = {
        "added_neighborhood": re.compile(
            r"Added neighborhood sample at index (\d+)\."
        ),
        "high_entropy": re.compile(
            r"High entropy sample at index (\d+) with entropy"
        ),
        "added_history": re.compile(
            r"Added (\d+) history neighborhood for sample at index (\d+)\."
        ),
        "already_exists": re.compile(
            r"Index (\d+) already exists in memory\."
        ),
        "Updating": re.compile(r"Updating model with (\d+) samples\."),
        "random_sample": re.compile(r"random sample at index (\d+)\."),
    }

    # Read log lines from a file (replace 'log_file.txt' with your log file path)
    with open(logs_dir, "r") as log_file:
        for line in log_file:
            line = line.strip()

            # Check for 'Updating model with N samples' pattern
            match = regex_patterns["Updating"].search(line)
            if match:
                num_updates += 1
                continue

            # Check for 'Index already exists in memory' pattern
            match = regex_patterns["already_exists"].search(line)
            if match:
                total_count -= 1
                continue

            # Check for 'Added neighborhood sample' pattern
            match = regex_patterns["added_neighborhood"].search(line)
            if match:
                index = int(match.group(1))
                memory_indices.add(index)
                total_count += 1
                continue

            # Check for 'High entropy sample' pattern
            match = regex_patterns["high_entropy"].search(line)
            if match:
                index = int(match.group(1))
                memory_indices.add(index)
                total_count += 1
                continue

            # Check for 'Added N history neighborhood' pattern
            match = regex_patterns["added_history"].search(line)
            if match:
                N = int(match.group(1))
                index = int(match.group(2))
                for idx in range(index - N, index):
                    memory_indices.add(idx)
                    total_count += 1
                continue
            match = regex_patterns["random_sample"].search(line)
            if match:
                index = int(match.group(1))
                memory_indices.add(index)
                total_count += 1
    # Output the total count of samples added to memory
    return (900 + total_count) * 4 / duration, num_updates * 3600 / duration


def calc_score_event_based(df, report_full_event_scores=False, dir_path=None):
    pred_labels = df["predicted_label"]
    true_labels = df["true_label"]
    if not isinstance(pred_labels, np.ndarray):
        pred_labels = pred_labels.to_numpy()
    if not isinstance(true_labels, np.ndarray):
        true_labels = true_labels.to_numpy()

    fs = 1
    all_smooth = []
    # Spliting the pred_lables and true_lables based on segment_id
    if df["segment_id"].nunique() > 1:  # more than 1 segment
        # print('Warning: chunk file has events from different segments')
        # spliting the dataframe based on segment_id
        df_lst = []
        for segment_id in df["segment_id"].unique():
            df_lst.append(df[df["segment_id"] == segment_id])
        # calculating the scores for each segment
        fp_lst = []
        tp_lst = []
        ref_p_lst = []  # refTrue is fn + tp
        fp_smooth_lst = []
        tp_smooth_lst = []
        ref_p_smooth_lst = []
        num_samples_lst = []
        temp_lst = []
        temp_lst_2 = []
        len_msk_list = []

        for df_segment in df_lst:
            index = df_segment.index.tolist()
            pred_labels_segment = pred_labels[index]
            true_labels_segment = true_labels[index]

            # Apply median filter to smooth the predictions
            pred_labels_smooth = medfilt(
                pred_labels_segment, kernel_size=FILTER_SIZE
            )
            all_smooth.append(pred_labels_smooth)
            # Compute event-based scores for unsmoothed predictions using existing method
            ref = Annotation(true_labels_segment, fs)
            hyp = Annotation(pred_labels_smooth, fs)

            param = scoring.EventScoring.Parameters(
                toleranceStart=30,
                toleranceEnd=60,
                minOverlap=0,
                maxEventDuration=5 * 60,
                minDurationBetweenEvents=90,
            )

            scores = scoring.EventScoring(ref, hyp, param)
            fp_lst.append(scores.fp)
            tp_lst.append(scores.tp)
            ref_p_lst.append(scores.refTrue)
            num_samples_lst.append(scores.numSamples)
            temp_lst.append(len(pred_labels_smooth))
            temp_lst_2.append(len(true_labels_segment))
            len_msk_list.append(hyp.mask.shape)
            # Compute confusion matrix for smoothed predictions
            cm = confusion_matrix(
                true_labels_segment, pred_labels_smooth, labels=[0, 1]
            )
            tn_smooth, fp_smooth, fn_smooth, tp_smooth = cm.ravel()

            # Reference positives (total actual positives)
            ref_p_smooth = tp_smooth + fn_smooth

            # Append to lists
            fp_smooth_lst.append(fp_smooth)
            tp_smooth_lst.append(tp_smooth)
            ref_p_smooth_lst.append(ref_p_smooth)

    # Sum over all segments
    fp = sum(fp_lst)
    tp = sum(tp_lst)
    ref_p = sum(ref_p_lst)

    fp_smooth = sum(fp_smooth_lst)
    tp_smooth = sum(tp_smooth_lst)
    ref_p_smooth = sum(ref_p_smooth_lst)

    total_num_samples = sum(num_samples_lst)

    # Compute F1 score for unsmoothed predictions
    if ref_p == 0 or (tp + fp) == 0:
        f1 = np.nan
    else:
        f1 = 2 * tp / (ref_p + tp + fp)

    # Compute F1 score for smoothed predictions
    if ref_p_smooth == 0 or (tp_smooth + fp_smooth) == 0:
        f1_smooth = np.nan
    else:
        f1_smooth = 2 * tp_smooth / (ref_p_smooth + tp_smooth + fp_smooth)

    if report_full_event_scores:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / ref_p if ref_p > 0 else 0

    if dir_path:
        # Save the smoothed predictions
        df["smoothed_label"] = np.concatenate(all_smooth)
        dir_path = dir_path.replace(".csv", "_smoothed.csv")
        df.to_csv(dir_path, index=False)
    # Compute false positive rate for smoothed predictions
    fpRate_smooth = fp_smooth / (total_num_samples / fs / 3600 / 24)
    fpRate = fp / (sum(temp_lst) / fs / 3600 / 24)
    if report_full_event_scores:
        return f1_smooth, fpRate_smooth, f1, fpRate, precision, recall, fp, tp
    else:
        return f1_smooth, fpRate_smooth, f1, fpRate


def calc_results(dir_path, report_full_event_scores=False):
    df = pd.read_csv(dir_path)
    f1 = f1_score(df["true_label"], df["predicted_label"], zero_division=0)
    sens = recall_score(
        df["true_label"], df["predicted_label"], zero_division=0
    )
    prec = precision_score(
        df["true_label"], df["predicted_label"], zero_division=0
    )
    # f1_smooth, fpRate_smooth, f1_event, fprate_events = calc_score_event_based(

    return (
        f1,
        *calc_score_event_based(df, report_full_event_scores, dir_path),
        sens,
        prec,
    )


def main():
    parser = ap.ArgumentParser()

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
        "--sotre_dir",
        type=str,
        default="final_results",
        help="Path to the final results directory",
    )

    args = parser.parse_args()

    # List all subfolders (experiments) in the results and labels directories
    res_exp_list = [
        name
        for name in os.listdir(args.results_dir)
        if os.path.isdir(os.path.join(args.results_dir, name))
    ]
    lab_exp_list = [
        name
        for name in os.listdir(args.labels_dir)
        if os.path.isdir(os.path.join(args.labels_dir, name))
    ]

    exp_list = [exp for exp in lab_exp_list if exp in res_exp_list]

    # Check for experiments ending with S0, S1, and S2
    required_suffixes = ["S0", "S1", "S2"]
    missing = []
    for suffix in required_suffixes:
        found = any(exp.endswith(suffix) for exp in exp_list)
        if not found:
            missing.append(suffix)
    if missing:
        raise RuntimeError(
            f"Missing required experiments with suffixes: {', '.join(missing)}"
        )
    print(f"Found experiments: {exp_list}")
    patient_list = list(range(1, 25))
    data = []
    for i, exp in tqdm(enumerate(exp_list), total=len(exp_list)):
        for pat in patient_list:
            csv_dir = os.path.join(
                f"{args.labels_dir}/{exp}/patient_{pat}/results_{exp}_pat_{pat:02}.csv",
            )
            logs_dir = os.path.join(
                f"{args.results_dir}/{exp}/{pat:02}/{exp}.log"
            )
            # Calculate results
            results = calc_results(csv_dir, report_full_event_scores=True)
            f1 = results[3]
            far = results[4]
            precision = results[5]
            recall = results[6]
            fp = results[7]
            tp = results[8]
            # Convert nan to 0 and round to two decimal places
            f1 = 0 if np.isnan(f1) else round(100 * f1, 2)
            far = 0 if np.isnan(far) else round(far, 2)

            # Calculate the number of samples added to memory and number of updates
            if exp == "global":
                samples_added = 0
                num_updates = 0
            else:
                samples_added, num_updates = calc_labels_update(
                    logs_dir, csv_dir
                )
                samples_added = round(100 * samples_added, 2)
                num_updates = round(100 * num_updates, 2)

            # Append the results to the data list
            data.append(
                {
                    "Experiment": exp,
                    "Patient": pat,
                    "F1": f1,
                    "FAR": far,
                    "Samples Added": samples_added,
                    "Updates": num_updates,
                }
            )
            data[-1]["Precision"] = round(100 * precision, 2)
            data[-1]["Recall"] = round(100 * recall, 2)
            data[-1]["FP"] = fp
            data[-1]["TP"] = tp
            data[-1]["f1_sam"] = results[0]
            data[-1]["f1_smooth"] = results[1]
            data[-1]["far_sam"] = results[2]
            data[-1]["sen"] = results[-2]
            data[-1]["prec"] = results[-1]

    # Create a DataFrame from the data list
    df = pd.DataFrame(data)
    metrics = ["F1", "FAR", "Samples Added", "Updates", "Precision", "Recall"]

    # Group by 'Experiment' and calculate mean F1 and FAR scores
    df = df.groupby("Experiment")[metrics].mean().reset_index()
    df["Updates"] = round((df["Updates"] - 3.07) * 0.24, 2)
    df["Samples Added"] = round((df["Samples Added"] - 3.07) * 0.24 * 60, 2)

    # Remove the seed part from 'Experiment' to get the base experiment name
    def remove_seed(exp):
        return re.sub(r"_S\d+$", "", exp)

    df["BaseExperiment"] = df["Experiment"].apply(remove_seed)

    # List of metrics to aggregate

    # Aggregate mean and std for each base experiment
    agg_dict = {m: ["mean", "std"] for m in metrics}
    agg_df = df.groupby("BaseExperiment").agg(agg_dict)

    # Flatten MultiIndex columns
    agg_df.columns = [
        "_".join(col)
        .replace("mean", "")
        .replace("_", "")
        .replace("std", "_std")
        for col in agg_df.columns
    ]
    agg_df = agg_df.reset_index().rename(
        columns={"BaseExperiment": "Experiment"}
    )

    agg_df = agg_df.round(2)
    print(agg_df)
    current_time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create the directory if it doesn't exist
    os.makedirs(args.sotre_dir, exist_ok=True)
    # Storing the results in a CSV file
    results_dir = os.path.join(
        args.sotre_dir, f"results_{current_time_str}.csv"
    )

    agg_df.to_csv(results_dir, index=False)

    print(f"Results saved to {results_dir}")


if __name__ == "__main__":
    main()
