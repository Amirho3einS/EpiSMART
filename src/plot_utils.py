import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from plotly.subplots import make_subplots
import numpy as np
import plotly.colors as colors
import matplotlib.pyplot as plt


def plot_all_metrics(selected_df):
    # Dynamically create a color map based on unique Threshold values
    unique_thresholds = selected_df["Threshold"].unique()
    colors_list = [
        "red",
        "green",
        "blue",
        "orange",
        "purple",
        "brown",
        "pink",
        "gray",
        "olive",
        "cyan",
    ]
    color_map = {
        thresh: colors_list[i % len(colors_list)]
        for i, thresh in enumerate(unique_thresholds)
    }
    selected_df["color"] = selected_df["Threshold"].map(color_map)

    # Map 'Neighborhood' to symbols

    # Dynamically create a symbol map based on unique Neighborhood values
    unique_neighborhoods = selected_df["Neighborhood"].unique()
    symbols_list = [
        "circle",
        "square",
        "diamond",
        "cross",
        "x",
        "triangle-up",
        "triangle-down",
        "triangle-left",
        "triangle-right",
        "pentagon",
        "hexagon",
        "star",
        "hourglass",
        "bowtie",
        "circle-open",
        "square-open",
        "diamond-open",
        "cross-open",
        "x-open",
    ]
    symbol_map = {
        neigh: symbols_list[i % len(symbols_list)]
        for i, neigh in enumerate(unique_neighborhoods)
    }
    selected_df["symbol"] = selected_df["Neighborhood"].map(symbol_map)

    # Map 'AddS' to marker line width
    selected_df["marker_line_width"] = selected_df["AddS"].map(
        {"AddS": 2, "No AddS": 0}
    )
    fig = go.Figure()
    # Since we're dealing with custom markers, we'll create separate scatter traces for each 'Threshold', 'Neighborhood', and 'AddS' combination to generate the legends.

    # Get unique values
    unique_thresholds = selected_df["Threshold"].unique()
    unique_neighborhoods = selected_df["Neighborhood"].unique()
    unique_AddS = selected_df["AddS"].unique()
    unique_update_counts = selected_df["Update Count"].unique()

    # Sort 'Update Count' for consistent legend ordering
    unique_update_counts = sorted(unique_update_counts)

    # Loop over each combination to create traces
    for thresh in unique_thresholds:
        for neigh in unique_neighborhoods:
            for addS in unique_AddS:
                df_subset = selected_df[
                    (selected_df["Threshold"] == thresh)
                    & (selected_df["Neighborhood"] == neigh)
                    & (selected_df["AddS"] == addS)
                ]
                if df_subset.empty:
                    continue
                # Use the mapping to get color and symbol
                color = color_map[thresh]
                symbol = symbol_map[neigh]
                # Line width for 'AddS' border
                line_width = 2 if addS == "AddS" else 0
                # Add the trace
                fig.add_trace(
                    go.Scatter(
                        x=df_subset["Experiment_Number"],
                        y=df_subset["F1"],
                        mode="markers",
                        marker=dict(
                            size=df_subset["Update Count"],
                            symbol=symbol,
                            color=color,
                            line=dict(width=line_width, color="black"),
                        ),
                        hovertemplate=(
                            "Experiment: %{customdata[0]}<br>"
                            "F1 Score: %{y}<br>"
                            "Threshold: %{customdata[1]}<br>"
                            "Neighborhood: %{customdata[2]}<br>"
                            "Update Count: %{customdata[3]}<br>"
                            "AddS: %{customdata[4]}<extra></extra>"
                        ),
                        customdata=df_subset[
                            [
                                "Experiment",
                                "Threshold",
                                "Neighborhood",
                                "Update Count",
                                "AddS",
                            ]
                        ],
                        showlegend=False,  # Legends are added separately
                    )
                )

    # Compute average F1 scores per hyperparameter category
    DIST = 2

    # 1. Average F1 score per Threshold
    average_f1_threshold = (
        selected_df.groupby("Threshold")["F1"].mean().reset_index()
    )
    average_f1_threshold["x"] = 0  # Slightly offset x-position
    average_f1_threshold["color"] = average_f1_threshold["Threshold"].map(
        color_map
    )
    average_f1_threshold["symbol"] = "circle"  # Default symbol
    average_f1_threshold["line_width"] = 0  # No border

    # 2. Average F1 score per Neighborhood
    average_f1_neighborhood = (
        selected_df.groupby("Neighborhood")["F1"].mean().reset_index()
    )
    average_f1_neighborhood["x"] = 1 * DIST  # x-position at 0
    average_f1_neighborhood["color"] = "black"  # Default color
    average_f1_neighborhood["symbol"] = average_f1_neighborhood[
        "Neighborhood"
    ].map(symbol_map)
    average_f1_neighborhood["line_width"] = 0  # No border

    # 3. Average F1 score per AddS
    average_f1_addS = selected_df.groupby("AddS")["F1"].mean().reset_index()
    average_f1_addS["x"] = 2 * DIST  # Slightly offset x-position
    average_f1_addS["color"] = "black"  # Default color
    average_f1_addS["symbol"] = "circle"  # Default symbol
    average_f1_addS["line_width"] = average_f1_addS["AddS"].map(
        {"AddS": 2, "No AddS": 0}
    )

    # 4. Average F1 score per Update Count
    average_f1_update_count = (
        selected_df.groupby("Update Count")["F1"].mean().reset_index()
    )
    average_f1_update_count["x"] = 3 * DIST  # Slightly offset x-position
    average_f1_update_count["color"] = "black"  # Default color
    average_f1_update_count["symbol"] = "circle"  # Default symbol
    average_f1_update_count["line_width"] = 0
    average_f1_update_count["size"] = average_f1_update_count[
        "Update Count"
    ]  # Size corresponds to Update Count

    # Plot the averages on the graph

    # 1. Plot average F1 per Threshold
    fig.add_trace(
        go.Scatter(
            x=average_f1_threshold["x"],
            y=average_f1_threshold["F1"],
            mode="markers",
            marker=dict(
                size=15,  # Adjust size as needed
                symbol=average_f1_threshold["symbol"],
                color=average_f1_threshold["color"],
                line=dict(
                    width=average_f1_threshold["line_width"], color="black"
                ),
            ),
            hovertemplate=(
                "Average F1 Score: %{y:.4f}<br>"
                "Threshold: %{customdata[0]}<extra></extra>"
            ),
            customdata=average_f1_threshold[["Threshold"]],
            name="Avg F1 per Threshold",
            showlegend=False,
        )
    )

    # 2. Plot average F1 per Neighborhood
    fig.add_trace(
        go.Scatter(
            x=average_f1_neighborhood["x"],
            y=average_f1_neighborhood["F1"],
            mode="markers",
            marker=dict(
                size=15,  # Adjust size as needed
                symbol=average_f1_neighborhood["symbol"],
                color=average_f1_neighborhood["color"],
                line=dict(
                    width=average_f1_neighborhood["line_width"], color="black"
                ),
            ),
            hovertemplate=(
                "Average F1 Score: %{y:.4f}<br>"
                "Neighborhood: %{customdata[0]}<extra></extra>"
            ),
            customdata=average_f1_neighborhood[["Neighborhood"]],
            name="Avg F1 per Neighborhood",
            showlegend=False,
        )
    )

    # 3. Plot average F1 per AddS
    fig.add_trace(
        go.Scatter(
            x=average_f1_addS["x"],
            y=average_f1_addS["F1"],
            mode="markers",
            marker=dict(
                size=15,  # Adjust size as needed
                symbol=average_f1_addS["symbol"],
                color=average_f1_addS["color"],
                line=dict(width=average_f1_addS["line_width"], color="black"),
            ),
            hovertemplate=(
                "Average F1 Score: %{y:.4f}<br>"
                "AddS: %{customdata[0]}<extra></extra>"
            ),
            customdata=average_f1_addS[["AddS"]],
            name="Avg F1 per AddS",
            showlegend=False,
        )
    )

    # 4. Plot average F1 per Update Count
    fig.add_trace(
        go.Scatter(
            x=average_f1_update_count["x"],
            y=average_f1_update_count["F1"],
            mode="markers",
            marker=dict(
                size=average_f1_update_count["size"],
                symbol=average_f1_update_count["symbol"],
                color=average_f1_update_count["color"],
                line=dict(
                    width=average_f1_update_count["line_width"], color="black"
                ),
            ),
            hovertemplate=(
                "Average F1 Score: %{y:.4f}<br>"
                "Update Count: %{customdata[0]}<extra></extra>"
            ),
            customdata=average_f1_update_count[["Update Count"]],
            name="Avg F1 per Update Count",
            showlegend=False,
        )
    )

    # Create custom legend entries

    # 1. Custom legend entries for 'Threshold' (colors)
    for thresh in unique_thresholds:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=10,
                    color=color_map[thresh],
                    symbol="circle",
                    line=dict(width=0),
                ),
                legendgroup="Threshold",
                legendgrouptitle_text="Threshold",
                name=f"Threshold: {thresh}",
                showlegend=True,
            )
        )

    # 2. Custom legend entries for 'Neighborhood' (symbols)
    for neigh in unique_neighborhoods:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=10,
                    color="black",
                    symbol=symbol_map[neigh],
                    line=dict(width=0),
                ),
                legendgroup="Neighborhood",
                legendgrouptitle_text="Neighborhood",
                name=f"Neighborhood: {neigh}",
                showlegend=True,
            )
        )

    # 3. Custom legend entries for 'AddS' (border or no border)
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=10, color="black", symbol="circle", line=dict(width=0)
            ),
            legendgroup="AddS",
            legendgrouptitle_text="AddS",
            name="No AddS",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=10,
                color="black",
                symbol="circle",
                line=dict(width=2, color="black"),
            ),
            legendgroup="AddS",
            legendgrouptitle_text="AddS",
            name="AddS",
            showlegend=True,
        )
    )

    # 4. Custom legend entries for 'Update Count' (marker sizes)
    for uc in unique_update_counts:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=uc, color="black", symbol="circle", line=dict(width=0)
                ),
                legendgroup="Update Count",
                legendgrouptitle_text="Update Count",
                name=f"Update Count: {uc}",
                showlegend=True,
            )
        )

    # Adjust the x-axis to include the new x positions
    max_x = selected_df["Experiment_Number"].max()
    fig.update_layout(
        title="F1 Score vs Experiments Sorted by F1 Score",
        xaxis=dict(
            title="Experiments (Sorted by F1 Score)",
            range=[-1, max_x + 1],  # Adjust as needed
        ),
        yaxis=dict(title="F1 Score"),
        width=1200,
        height=800,
        legend=dict(title="Legend", itemsizing="constant"),
    )

    # Show the plot
    fig.show()


def plot_bar_metric_with_error_bars(selected_df, metric_name, only_addS=False):
    # List of valid metrics and their corresponding std columns
    valid_metrics = {
        "F1": "F1_std",
        "FAR": "FAR_std",
        "Samples Added": "Samples Added_std",
        "Updates": "Updates_std",
    }

    if metric_name not in valid_metrics:
        print(
            f"Invalid metric name. Please choose from {list(valid_metrics.keys())}."
        )
        return

    metric_std_name = valid_metrics[metric_name]

    # Optionally filter the data for only 'AddS' experiments
    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Prepare DataFrames for each hyperparameter
    # For Threshold
    df_threshold = (
        filtered_df.groupby("Threshold")[[metric_name, metric_std_name]]
        .agg({metric_name: "mean", metric_std_name: "mean"})
        .reset_index()
    )
    df_threshold["Hyperparameter"] = "Threshold"
    df_threshold.rename(columns={"Threshold": "Value"}, inplace=True)
    df_threshold["Value"] = df_threshold["Value"].astype(str)

    # For Neighborhood
    df_neighborhood = (
        filtered_df.groupby("Neighborhood")[[metric_name, metric_std_name]]
        .agg({metric_name: "mean", metric_std_name: "mean"})
        .reset_index()
    )
    df_neighborhood["Hyperparameter"] = "Neighborhood"
    df_neighborhood.rename(columns={"Neighborhood": "Value"}, inplace=True)
    df_neighborhood["Value"] = (
        df_neighborhood["Value"].astype(str) + " (Neighborhood)"
    )

    # For Update Count
    df_update_count = (
        filtered_df.groupby("Update Count")[[metric_name, metric_std_name]]
        .agg({metric_name: "mean", metric_std_name: "mean"})
        .reset_index()
    )
    df_update_count["Hyperparameter"] = "Update Count"
    df_update_count.rename(columns={"Update Count": "Value"}, inplace=True)
    df_update_count["Value"] = (
        df_update_count["Value"].astype(str) + " (Update Count)"
    )

    # For AddS (only include if not filtering for 'AddS' experiments)
    if not only_addS:
        df_addS = (
            filtered_df.groupby("AddS")[[metric_name, metric_std_name]]
            .agg({metric_name: "mean", metric_std_name: "mean"})
            .reset_index()
        )
        df_addS["Hyperparameter"] = "AddS"
        df_addS.rename(columns={"AddS": "Value"}, inplace=True)
        df_addS["Value"] = df_addS["Value"].astype(str)
        dfs_to_concat = [
            df_threshold,
            df_neighborhood,
            df_addS,
            df_update_count,
        ]
    else:
        dfs_to_concat = [df_threshold, df_neighborhood, df_update_count]

    # Combine all DataFrames into one
    df_combined = pd.concat(dfs_to_concat, ignore_index=True)

    # Keep only the necessary columns
    df_combined = df_combined[
        ["Hyperparameter", "Value", metric_name, metric_std_name]
    ]

    # Assign numeric x positions to hyperparameters
    if only_addS:
        hyperparameter_order = ["Threshold", "Neighborhood", "Update Count"]
    else:
        hyperparameter_order = [
            "Threshold",
            "Neighborhood",
            "AddS",
            "Update Count",
        ]
    hyperparameter_positions = {
        hp: i for i, hp in enumerate(hyperparameter_order)
    }

    # Prepare the data for plotting
    # For each hyperparameter, create a list of x positions for its values
    bar_traces = []
    color_sequence = (
        px.colors.qualitative.Plotly
    )  # You can choose any color sequence you like
    value_colors = {}  # To keep track of colors assigned to each 'Value'

    # Get all unique values across hyperparameters
    unique_values = df_combined["Value"].unique()

    # Assign colors to each unique value
    for i, val in enumerate(unique_values):
        value_colors[val] = color_sequence[i % len(color_sequence)]

    # Calculate bar width
    group_width = 0.8  # Width of each group
    max_num_values = (
        df_combined.groupby("Hyperparameter")["Value"].nunique().max()
    )
    bar_width = group_width / max_num_values

    # Create bars for each hyperparameter
    for hp in hyperparameter_order:
        df_hp = df_combined[df_combined["Hyperparameter"] == hp]
        values = df_hp["Value"].unique()
        num_values = len(values)
        hp_position = hyperparameter_positions[hp]
        # Centering bars around the group position
        if num_values > 1:
            start_position = hp_position - (group_width / 2) + (bar_width / 2)
        else:
            start_position = (
                hp_position  # Center the bar if there's only one value
            )
        for i, val in enumerate(values):
            df_val = df_hp[df_hp["Value"] == val]
            if num_values > 1:
                x_positions = [start_position + i * bar_width] * len(df_val)
            else:
                x_positions = [hp_position] * len(df_val)
            bar_traces.append(
                go.Bar(
                    x=x_positions,
                    y=df_val[metric_name],
                    name=val,
                    width=bar_width if num_values > 1 else group_width / 2,
                    marker_color=value_colors[val],
                    error_y=dict(
                        type="data",
                        array=df_val[metric_std_name],
                        visible=True,
                    ),
                    text=df_val[metric_name].round(2),
                    textposition="outside",
                    hovertemplate=(
                        "Hyperparameter: %{customdata[0]}<br>"
                        "Value: %{customdata[1]}<br>"
                        f"{metric_name}: " + "%{y:.2f}<br>"
                        f"{metric_name} Std Dev: "
                        + "%{customdata[2]:.2f}<extra></extra>"
                    ),
                    customdata=df_val[
                        ["Hyperparameter", "Value", metric_std_name]
                    ],
                )
            )

    # Create the figure
    fig = go.Figure(data=bar_traces)

    # Update layout
    fig.update_layout(
        barmode="group",
        title=f"Average {metric_name} per Hyperparameter Value"
        + (" (Only AddP Experiments)" if only_addS else ""),
        yaxis_title=f"Average {metric_name}",
        xaxis_title="Hyperparameter",
        legend_title="Hyperparameter Value",
        width=1000,
        height=600,
        xaxis=dict(
            tickmode="array",
            tickvals=list(hyperparameter_positions.values()),
            ticktext=hyperparameter_order,
        ),
    )

    # Adjust the spacing between bars
    fig.update_layout(
        bargap=0.15,  # Gap between bars within a group
        bargroupgap=0.1,  # Gap between bar groups
    )

    # Set y-axis limit if needed (optional)
    # y_min = df_combined[metric_name].min() - df_combined[metric_std_name].max()
    # y_max = df_combined[metric_name].max() + df_combined[metric_std_name].max()
    # fig.update_yaxes(range=[y_min, y_max])

    # Show the plot
    fig.show()


def plot_f1_vs_cost(selected_df, cost_metric, only_addS=False):
    # List of valid cost metrics and their corresponding std columns
    valid_cost_metrics = {
        "Samples Added": "Samples Added_std",
        "Updates": "Updates_std",
    }

    if cost_metric not in valid_cost_metrics:
        print(
            f"Invalid cost metric. Please choose from {list(valid_cost_metrics.keys())}."
        )
        return

    cost_metric_std = valid_cost_metrics[cost_metric]

    # Ensure the necessary columns are present
    required_columns = [
        "F1",
        "F1_std",
        cost_metric,
        cost_metric_std,
        "AddS",
        "FAR",
        "FAR_std",
    ]
    for col in required_columns:
        if col not in selected_df.columns:
            print(f"Column '{col}' is missing in the DataFrame.")
            return

    # Optionally filter the data
    if only_addS:
        df = selected_df[selected_df["AddS"] == "AddS"].copy()
    else:
        df = selected_df.copy()

    # Sort the data based on the cost metric
    df.sort_values(by=cost_metric, inplace=True)

    # Create the plot
    fig = px.scatter(
        df,
        x=cost_metric,
        y="F1",
        # error_x=cost_metric_std,
        # error_y='F1_std',
        color="FAR",
        color_continuous_scale="RdYlGn_r",  # Reversed to have lower FAR as green, higher FAR as red
        hover_data={
            cost_metric: True,
            "F1": ":.2f",
            cost_metric_std: ":.2f",
            "F1_std": ":.2f",
            "FAR": ":.4f",
            "FAR_std": ":.4f",
        },
        title=f"F1 Score vs {cost_metric} (Cost)"
        + (" (Only AddS Experiments)" if only_addS else ""),
        labels={
            cost_metric: f"{cost_metric} (Cost)",
            "F1": "F1 Score",
            "FAR": "FAR",
        },
    )

    # Update the layout
    fig.update_layout(
        width=800,
        height=600,
        xaxis_title=cost_metric,
        yaxis_title="F1 Score",
        coloraxis_colorbar_title="FAR",
    )

    # Increase marker size
    fig.update_traces(marker=dict(size=12))

    # Show the plot
    fig.show()


def plot_f1_vs_cost_more_detail(selected_df, cost_metric, only_addS=False):
    # List of valid cost metrics and their corresponding std columns
    valid_cost_metrics = {
        "Samples Added": "Samples Added_std",
        "Updates": "Updates_std",
    }

    if cost_metric not in valid_cost_metrics:
        print(
            f"Invalid cost metric. Please choose from {list(valid_cost_metrics.keys())}."
        )
        return

    cost_metric_std = valid_cost_metrics[cost_metric]

    # Ensure the necessary columns are present
    required_columns = [
        "F1",
        "F1_std",
        cost_metric,
        cost_metric_std,
        "Threshold",
        "Neighborhood",
        "Update Count",
        "AddS",
    ]
    for col in required_columns:
        if col not in selected_df.columns:
            print(f"Column '{col}' is missing in the DataFrame.")
            return

    # Optionally filter the data
    if only_addS:
        df = selected_df[selected_df["AddS"] == "AddS"].copy()
    else:
        df = selected_df.copy()

    # Convert data types if necessary
    df["Threshold"] = df["Threshold"].astype(str)
    df["Neighborhood"] = df["Neighborhood"].astype(str)
    df["Update Count"] = df["Update Count"].astype(str)

    # Sort the data based on the cost metric
    df.sort_values(by=cost_metric, inplace=True)

    # Create the plot
    fig = px.scatter(
        df,
        x=cost_metric,
        y="F1",
        # error_x=cost_metric_std,
        # error_y='F1_std',
        color="Threshold",
        symbol="Neighborhood",
        size=df["Update Count"].astype(int),
        hover_data={
            "Threshold": True,
            "Neighborhood": True,
            "Update Count": True,
            "AddS": True,
            cost_metric: True,
            "F1": ":.2f",
            cost_metric_std: ":.2f",
            "F1_std": ":.2f",
        },
        title=f"F1 Score vs {cost_metric} (Cost)"
        + (" (Only AddS Experiments)" if only_addS else ""),
        labels={cost_metric: f"{cost_metric} (Cost)", "F1": "F1 Score"},
    )

    # Update the layout
    fig.update_layout(
        width=1000,
        height=600,
        legend_title="Threshold",
        xaxis_title=cost_metric,
        yaxis_title="F1 Score",
    )

    # Show the plot
    fig.show()


def plot_box_metric_with_error_bars(selected_df, metric_name, only_addS=False):
    # List of valid metrics
    valid_metrics = ["F1", "FAR", "Samples Added", "Updates"]

    if metric_name not in valid_metrics:
        print(f"Invalid metric name. Please choose from {valid_metrics}.")
        return

    # Optionally filter the data for only 'AddS' experiments
    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()
        # filtered_df = selected_df[selected_df['AddS'] != 'AddS']

    # Prepare DataFrames for each hyperparameter
    # For Threshold
    df_threshold = filtered_df[["Threshold", metric_name]].copy()
    df_threshold["Hyperparameter"] = "Threshold"
    df_threshold.rename(columns={"Threshold": "Value"}, inplace=True)
    df_threshold["Value"] = df_threshold["Value"].astype(str)

    # For Neighborhood
    df_neighborhood = filtered_df[["Neighborhood", metric_name]].copy()
    df_neighborhood["Hyperparameter"] = "Neighborhood"
    df_neighborhood.rename(columns={"Neighborhood": "Value"}, inplace=True)
    df_neighborhood["Value"] = (
        df_neighborhood["Value"].astype(str) + " (Neighborhood)"
    )

    # For Update Count
    df_update_count = filtered_df[["Update Count", metric_name]].copy()
    df_update_count["Hyperparameter"] = "Update Count"
    df_update_count.rename(columns={"Update Count": "Value"}, inplace=True)
    df_update_count["Value"] = (
        df_update_count["Value"].astype(str) + " (Update Count)"
    )

    # For AddS (only include if not filtering for 'AddS' experiments)
    if not only_addS:
        df_addS = filtered_df[["AddS", metric_name]].copy()
        df_addS["Hyperparameter"] = "AddS"
        df_addS.rename(columns={"AddS": "Value"}, inplace=True)
        df_addS["Value"] = df_addS["Value"].astype(str)
        dfs_to_concat = [
            df_threshold,
            df_neighborhood,
            df_addS,
            df_update_count,
        ]
    else:
        dfs_to_concat = [df_threshold, df_neighborhood, df_update_count]

    # Combine all DataFrames into one
    df_combined = pd.concat(dfs_to_concat, ignore_index=True)

    # Assign hyperparameter order
    if only_addS:
        hyperparameter_order = ["Threshold", "Neighborhood", "Update Count"]
    else:
        hyperparameter_order = [
            "Threshold",
            "Neighborhood",
            "AddS",
            "Update Count",
        ]

    # Prepare the data for plotting
    box_traces = []
    color_sequence = (
        px.colors.qualitative.Plotly
    )  # Choose any color sequence you like
    value_colors = {}  # To keep track of colors assigned to each 'Value'

    # Get all unique values across hyperparameters
    unique_values = df_combined["Value"].unique()

    # Assign colors to each unique value
    for i, val in enumerate(unique_values):
        value_colors[val] = color_sequence[i % len(color_sequence)]

    # Create box plots for each hyperparameter value
    for hp in hyperparameter_order:
        df_hp = df_combined[df_combined["Hyperparameter"] == hp]
        if hp != "AddS":
            values = sorted(
                df_hp["Value"].unique(), key=lambda x: float(x.split()[0])
            )
        else:
            values = sorted(df_hp["Value"].unique())
        for val in values:
            df_val = df_hp[df_hp["Value"] == val]
            box_traces.append(
                go.Box(
                    y=df_val[metric_name],
                    x=[hp] * len(df_val),
                    name=val,
                    marker_color=value_colors[val],
                    boxpoints="all",
                    jitter=0.5,
                    pointpos=-1.8,
                    marker=dict(size=2),
                    showlegend=True,
                    hovertemplate=(
                        "Hyperparameter: %{x}<br>"
                        "Value: " + val + "<br>"
                        f"{metric_name}: " + "%{y:.2f}<extra></extra>"
                    ),
                )
            )

    # Create the figure
    fig = go.Figure(data=box_traces)

    # Update layout
    fig.update_layout(
        boxmode="group",
        title=f"{metric_name} Distribution per Hyperparameter Value"
        + (" (Only AddS Experiments)" if only_addS else ""),
        yaxis_title=f"{metric_name}"
        + ("(per day)" if metric_name in ["Samples Added", "Updates"] else ""),
        xaxis_title="Hyperparameter",
        legend_title="Hyperparameter Value",
        width=1000,
        height=600,
    )

    # Show the plot
    fig.show()


def plot_metric_vs_neighbors_bar(selected_df, metric_name):
    """
    Plots a bar plot of the aggregated (median) value of a single metric vs Neighborhood.

    Parameters:
      selected_df (pd.DataFrame): DataFrame containing the experiments data.
                                   Must include a "Neighborhood" column and the metric column.
      metric_name (str): The metric to plot (choose from "F1", "FAR", "Samples Added", "Updates").
    """
    # Validate that the provided metric is allowed.
    valid_metrics = ["F1", "FAR", "Samples Added", "Updates"]
    if metric_name not in valid_metrics:
        print(
            f"Invalid metric: {metric_name}. Please choose from {valid_metrics}."
        )
        return

    # Keep only rows where "Neighborhood" is not missing.
    df_neigh = selected_df.dropna(subset=["Neighborhood"]).copy()

    # Ensure Neighborhood and the metric column are numeric.
    df_neigh["Neighborhood"] = pd.to_numeric(
        df_neigh["Neighborhood"], errors="coerce"
    )
    df_neigh[metric_name] = pd.to_numeric(
        df_neigh[metric_name], errors="coerce"
    )

    # Group by Neighborhood and compute the median for the given metric.
    df_grouped = df_neigh.groupby("Neighborhood", as_index=False)[
        metric_name
    ].median()
    df_grouped = df_grouped.sort_values("Neighborhood")

    # Create a bar plot.
    fig = go.Figure(
        data=go.Bar(
            x=df_grouped["Neighborhood"],
            y=df_grouped[metric_name],
            marker_color="lightslategray",
        )
    )

    # Update layout settings.
    fig.update_layout(
        title=f"Median {metric_name} by Neighborhood",
        xaxis_title="Neighborhood",
        yaxis_title=metric_name,
        width=800,
        height=500,
    )

    fig.show()


def plot_neighborhood_median_dual_axis(
    selected_df, metric_group="performance"
):
    """
    Creates a dual-axis plot of median metrics per Neighborhood with IQR error bars.

    For each metric, the function computes:
      - The median (used as the central value)
      - The 25th (Q1) and 75th (Q3) percentiles
      - Lower error = median - Q1, and upper error = Q3 - median

    Parameters:
      selected_df (pd.DataFrame): DataFrame containing the experiments data.
                                   Must include a "Neighborhood" column and the relevant metric columns.
      metric_group (str): Either "performance" or "cost".
                          For "performance", the function plots:
                              - Left y-axis: Median F1 (error bars from IQR) with range fixed to [60,67]
                              - Right y-axis: Median FAR (error bars from IQR) with range fixed to [1,2]
                          For "cost", it plots:
                              - Left y-axis: Median Samples Added (with IQR error bars)
                              - Right y-axis: Median Updates (with IQR error bars)
    """
    # Keep only rows where "Neighborhood" is not missing.
    df_neigh = selected_df.dropna(subset=["Neighborhood"]).copy()

    # Define the metrics and y-axis labels (and ranges for performance) based on the metric group.
    if metric_group == "performance":
        metrics = ["F1", "FAR"]
        metric_names = ["F1", "FAR"]
        y_axis_ranges = {"F1": [60, 70], "FAR": [1, 3]}
        y_titles = {"F1": "F1", "FAR": "FAR"}
    elif metric_group == "cost":
        metrics = ["Samples Added", "Updates"]
        metric_names = ["Labeling Cost", "Computation Cost"]
        y_axis_ranges = None  # No fixed ranges for cost metrics
        y_titles = {
            "Samples Added": "Labeling Cost (Minutes labeld per day)",
            "Updates": "Computation Cost (Updates per day)",
        }
    else:
        print("Invalid metric_group. Please choose 'performance' or 'cost'.")
        return

    # Ensure the metric columns are numeric
    for col in metrics:
        df_neigh[col] = pd.to_numeric(df_neigh[col], errors="coerce")
    # Also convert Neighborhood to numeric if applicable
    df_neigh["Neighborhood"] = pd.to_numeric(
        df_neigh["Neighborhood"], errors="coerce"
    )

    # Group by Neighborhood and compute the median, Q1, and Q3 for each metric.
    df_median = (
        df_neigh.groupby("Neighborhood")[metrics].median().reset_index()
    )
    df_q1 = (
        df_neigh.groupby("Neighborhood")[metrics].quantile(0.25).reset_index()
    )
    df_q3 = (
        df_neigh.groupby("Neighborhood")[metrics].quantile(0.75).reset_index()
    )

    # Merge the median, Q1, and Q3 dataframes on Neighborhood.
    # For clarity, the median columns will retain their original names.
    # The Q1 and Q3 columns will be renamed accordingly.
    df_agg = pd.merge(
        df_median, df_q1, on="Neighborhood", suffixes=("", "_q1")
    )
    df_agg = pd.merge(df_agg, df_q3, on="Neighborhood", suffixes=("", "_q3"))

    # Compute the error bars (IQR) for each metric:
    #   lower error = median - Q1, upper error = Q3 - median.
    for m in metrics:
        df_agg[f"{m}_lower"] = df_agg[m] - df_agg[f"{m}_q1"]
        df_agg[f"{m}_upper"] = df_agg[f"{m}_q3"] - df_agg[m]

    # Sort the aggregated dataframe by Neighborhood
    df_agg = df_agg.sort_values("Neighborhood")

    # Create a Plotly figure with a secondary y-axis.
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Add trace for the first metric (left y-axis)
    fig.add_trace(
        go.Scatter(
            x=df_agg["Neighborhood"],
            y=df_agg[metrics[0]],
            mode="lines+markers",
            name=metric_names[0],
            marker=dict(size=8),
            error_y=dict(
                type="data",
                array=df_agg[f"{metrics[0]}_upper"],
                arrayminus=df_agg[f"{metrics[0]}_lower"],
                visible=True,
            ),
        ),
        secondary_y=False,
    )

    # Add trace for the second metric (right y-axis)
    fig.add_trace(
        go.Scatter(
            x=df_agg["Neighborhood"],
            y=df_agg[metrics[1]],
            mode="lines+markers",
            name=metric_names[1],
            marker=dict(size=8),
            error_y=dict(
                type="data",
                array=df_agg[f"{metrics[1]}_upper"],
                arrayminus=df_agg[f"{metrics[1]}_lower"],
                visible=True,
            ),
        ),
        secondary_y=True,
    )

    # Update the axis titles.
    fig.update_xaxes(title_text="Neighborhood")
    fig.update_yaxes(title_text=y_titles[metrics[0]], secondary_y=False)
    fig.update_yaxes(title_text=y_titles[metrics[1]], secondary_y=True)

    # If performance metrics, fix the y-axis ranges.
    if metric_group == "performance":
        fig.update_yaxes(range=y_axis_ranges["F1"], secondary_y=False)
        fig.update_yaxes(range=y_axis_ranges["FAR"], secondary_y=True)

    # Update the overall layout.
    fig.update_layout(
        title_text=f"Median {' & '.join(metric_names)} by Neighborhood (with IQR error bars)",
        width=800,
        height=500,
    )

    fig.show()


def plot_hp_with_error_box(selected_df, hyperparameter_name, only_addS=False):
    # List of valid hyperparameters
    valid_hyperparameters = [
        "Threshold",
        "Neighborhood",
        "Update Count",
        "AddS",
    ]

    if hyperparameter_name not in valid_hyperparameters:
        print(
            f"Invalid hyperparameter name. Please choose from {valid_hyperparameters}."
        )
        return

    # Optionally filter the data for only 'AddS' experiments
    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Prepare DataFrame for the specified hyperparameter
    df_hp = filtered_df[
        [hyperparameter_name, "F1", "FAR", "Samples Added", "Updates"]
    ].copy()
    df_hp["Value"] = df_hp[hyperparameter_name].astype(str)

    # List of metrics
    metrics = ["F1", "FAR", "Samples Added", "Updates"]

    # Create subplots: 2 rows, 2 columns
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=2, subplot_titles=metrics)

    # Assign colors to each unique hyperparameter value
    unique_values = df_hp["Value"].unique()
    color_sequence = px.colors.qualitative.Plotly
    value_colors = {
        val: color_sequence[i % len(color_sequence)]
        for i, val in enumerate(unique_values)
    }

    # Create box plots for each metric
    for i, metric in enumerate(metrics):
        row = i // 2 + 1
        col = i % 2 + 1

        # Sort values (reverse order if 'Neighborhood' to match original code)
        if hyperparameter_name == "Neighborhood":
            sorted_values = sorted(
                unique_values, key=lambda x: float(x), reverse=True
            )
        else:
            sorted_values = sorted(unique_values, key=lambda x: float(x))

        for val in sorted_values:
            df_val = df_hp[df_hp["Value"] == val]
            if not df_val.empty:
                fig.add_trace(
                    go.Box(
                        y=df_val[metric],
                        x=[val] * len(df_val),
                        name=val,
                        marker_color=value_colors[val],
                        boxpoints="all",
                        jitter=0.5,
                        pointpos=-1.8,
                        marker=dict(size=2),
                        showlegend=(i == 0),
                        hovertemplate=(
                            "Value: " + val + "<br>"
                            f"{metric}: " + "%{y:.2f}<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=col,
                )

        # Update x-axis and y-axis labels
        fig.update_xaxes(title_text=hyperparameter_name, row=row, col=col)
        fig.update_yaxes(
            title_text=metric
            + (" (%)" if metric in ["Samples Added", "Updates"] else ""),
            row=row,
            col=col,
        )

    # Update layout
    fig.update_layout(
        title=f"Metrics Distribution per {hyperparameter_name} Value"
        + (" (Only AddS Experiments)" if only_addS else ""),
        width=1000,
        height=600,
    )

    # Show the plot
    fig.show()


def plot_hp_with_error_bars(selected_df, hyperparameter_name, only_addS=False):
    # List of valid hyperparameters
    valid_hyperparameters = [
        "Threshold",
        "Neighborhood",
        "Update Count",
        "AddS",
    ]

    if hyperparameter_name not in valid_hyperparameters:
        print(
            f"Invalid hyperparameter name. Please choose from {valid_hyperparameters}."
        )
        return

    # Optionally filter the data for only 'AddS' experiments
    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Prepare DataFrame for the specified hyperparameter
    df_hp = filtered_df[
        [
            hyperparameter_name,
            "F1",
            "F1_std",
            "FAR",
            "FAR_std",
            "Samples Added",
            "Samples Added_std",
            "Updates",
            "Updates_std",
        ]
    ].copy()
    df_hp["Value"] = df_hp[hyperparameter_name].astype(str)

    # List of metrics
    metrics = ["F1", "FAR", "Samples Added", "Updates"]

    # Create subplots: 2 rows, 2 columns
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    import plotly.express as px

    fig = make_subplots(rows=2, cols=2, subplot_titles=metrics)

    # Assign colors to each unique hyperparameter value
    unique_values = df_hp["Value"].unique()
    color_sequence = px.colors.qualitative.Plotly
    value_colors = {
        val: color_sequence[i % len(color_sequence)]
        for i, val in enumerate(sorted(unique_values, key=lambda x: float(x)))
    }

    # Create bar plots for each metric
    for i, metric in enumerate(metrics):
        row = i // 2 + 1
        col = i % 2 + 1

        # Group by 'Value' and compute mean and std
        group_stats = (
            df_hp.groupby("Value")
            .agg(
                mean_metric=(metric, "mean"),
                std_metric=(metric, "std"),
            )
            .reset_index()
        )

        # Sort values (reverse order if 'Neighborhood' to match original code)
        if hyperparameter_name == "Neighborhood":
            sorted_values = sorted(
                group_stats["Value"], key=lambda x: float(x), reverse=True
            )
        else:
            sorted_values = sorted(
                group_stats["Value"], key=lambda x: float(x)
            )

        group_stats = (
            group_stats.set_index("Value").loc[sorted_values].reset_index()
        )

        fig.add_trace(
            go.Bar(
                x=group_stats["Value"],
                y=group_stats["mean_metric"],
                error_y=dict(type="data", array=group_stats["std_metric"]),
                marker_color=[
                    value_colors[val] for val in group_stats["Value"]
                ],
                showlegend=False,
                hovertemplate=(
                    hyperparameter_name
                    + ": %{x}<br>"
                    + metric
                    + ": %{y:.2f} ± %{error_y.array:.2f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        # Update x-axis and y-axis labels
        fig.update_xaxes(title_text=hyperparameter_name, row=row, col=col)
        fig.update_yaxes(
            title_text=metric
            + (" (%)" if metric in ["Samples Added", "Updates"] else ""),
            row=row,
            col=col,
        )

    # Update layout
    fig.update_layout(
        title=f"Metrics per {hyperparameter_name} Value"
        + (" (Only AddS Experiments)" if only_addS else ""),
        width=1000,
        height=600,
    )

    # Show the plot
    fig.show()


def plot_heatmaps(
    selected_df, only_addS=False, detailed=False, plot_shape="22"
):

    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Convert 'Threshold' and 'Update Count' to strings to treat them as categorical
    filtered_df["Threshold"] = filtered_df["Threshold"].astype(str)
    filtered_df["Update Count"] = filtered_df["Update Count"].astype(str)

    # Sort the unique values numerically but keep them as strings
    threshold_values = sorted(
        filtered_df["Threshold"].unique(), key=lambda x: float(x)
    )
    update_count_values = sorted(
        filtered_df["Update Count"].unique(), key=lambda x: float(x)
    )

    # Set the categories for the categorical data to maintain order
    filtered_df["Threshold"] = pd.Categorical(
        filtered_df["Threshold"], categories=threshold_values, ordered=True
    )
    filtered_df["Update Count"] = pd.Categorical(
        filtered_df["Update Count"],
        categories=update_count_values,
        ordered=True,
    )

    # List of metrics to plot
    metrics = ["F1", "FAR", "Samples Added", "Updates"]
    titles = [
        "F1",
        "FAR (per day)",
        # "Samples Added (Minutes per day)",
        "Labeling Cost (Minutes labeld per day)",
        "Computation Cost (Updates per day)",
    ]
    if detailed:
        metrics = ["F1", "FAR", "Recall", "Precision"]
        titles = ["F1", "FAR", "Recall", "Precision"]

    color_bar_titles = {
        "F1": "F1",
        "FAR": "FAR",
        "Recall": "Recall",
        "Precision": "Precision",
        "Samples Added": "Minutes",
        "Updates": "Updates",
    }
    if plot_shape == "22":
        rows = 2
        cols = 2
        column_widths = [0.45, 0.45]
        row_heights = [0.4, 0.4]
        horizontal_spacing = 0.15
        vertical_spacing = 0.15
    elif plot_shape == "14":
        rows = 1
        cols = 4
        column_widths = [0.2, 0.2, 0.2, 0.2]
        row_heights = [1]
        horizontal_spacing = 0.05
        vertical_spacing = 0.05
    # Create subplots with increased spacing
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles,
        horizontal_spacing=horizontal_spacing,
        vertical_spacing=vertical_spacing,
        column_widths=column_widths,
        row_heights=row_heights,
    )

    # For each metric, create a heatmap
    for i, metric in enumerate(metrics):
        row = i // cols + 1
        col = i % cols + 1

        # Pivot the DataFrame to create a matrix for the heatmap
        pivot_table = filtered_df.pivot(
            index="Threshold", columns="Update Count", values=metric
        )

        # Reindex to ensure all combinations are represented, filling missing values with NaN
        pivot_table = pivot_table.reindex(
            index=threshold_values, columns=update_count_values
        )

        # Prepare the axes
        x_values = pivot_table.columns.tolist()
        y_values = pivot_table.index.tolist()

        # Prepare the z-values (metric values)
        z_values = pivot_table.values

        # Prepare text annotations
        z_text = [
            [
                f"{val:.2f}" if val is not None and not np.isnan(val) else ""
                for val in row_vals
            ]
            for row_vals in z_values
        ]

        # Reverse colorscale for metrics where lower is better
        if metric in ["FAR", "Samples Added", "Updates"]:
            colorscale = colors.sequential.Viridis[
                ::-1
            ]  # Reverse the colorscale
        else:
            colorscale = colors.sequential.Viridis

        # Adjust colorbar position and size based on subplot position
        if plot_shape == "22":
            colorbar_x = 0.45 if col == 1 else 1.02  # Adjust x position
            colorbar_y = 1.0 - ((row - 1) * 0.55) - 0.2  # Adjust y position
            colorbar_len = 0.5  # Fraction of subplot height

        if plot_shape == "14":
            colorbar_x = 0.262 * col - 0.05  # Adjust based on columns
            colorbar_y = 0.5  # Place colorbars on top for better visibility
            colorbar_len = 1  # Fraction of subplot height

        colorbar_thickness = 20  # In pixels

        # Create the heatmap
        heatmap = go.Heatmap(
            x=x_values,
            y=y_values,
            z=z_values,
            text=z_text,  # Display values inside cells
            texttemplate="%{text}",  # Format of the text inside cells
            textfont={"color": "white"},
            colorscale=colorscale,
            colorbar=dict(
                title=color_bar_titles[metric],
                x=colorbar_x,
                y=colorbar_y,
                len=colorbar_len,
                thickness=colorbar_thickness,
                xanchor="left",
                yanchor="middle",
            ),
            hovertemplate="Update Count: %{x}<br>Threshold: %{y}<br>"
            + metric
            + ": %{z:.2f}<extra></extra>",
            zmin=np.nanmin(z_values),
            zmax=np.nanmax(z_values),
            xgap=1,  # Gap between cells
            ygap=1,
            showscale=True,  # Ensure each heatmap has its own colorbar
        )

        # Add the heatmap to the figure
        fig.add_trace(heatmap, row=row, col=col)

        # Update axes labels and tick formatting
        fig.update_xaxes(
            title_text="Update Count", row=row, col=col, type="category"
        )

        if plot_shape == "22" or (plot_shape == "14" and col == 1):
            fig.update_yaxes(
                title_text="Threshold", row=row, col=col, type="category"
            )
        # fig.update_yaxes(
        #     title_text="Threshold", row=row, col=col, type="category"
        # )

    # Update layout
    fig.update_layout(
        # title="Heatmaps of Metrics Across Threshold and Update Count",
        font=dict(size=18),  # Increase general font size for the entire plot
        width=2400 if plot_shape == "14" else 1200,  # Wider for 1x4 layout
        height=500 if plot_shape == "14" else 900,
        showlegend=False,
    )

    # # Adjust margins
    # if plot_shape == "22":
    #     fig.update_layout(margin=dict(l=80, r=80, t=80, b=80))
    # elif plot_shape == "14":
    #     fig.update_layout(margin=dict(l=50, r=50, t=50, b=50))

    # Show the plot
    fig.show()


def plot_heatmaps_paper(
    selected_df, only_addS=False, detailed=False, plot_shape="22"
):

    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Convert 'Threshold' and 'Update Count' to strings to treat them as categorical
    filtered_df["Threshold"] = filtered_df["Threshold"].astype(str)
    filtered_df["Update Count"] = filtered_df["Update Count"].astype(str)

    # Sort the unique values numerically but keep them as strings
    threshold_values = sorted(
        filtered_df["Threshold"].unique(), key=lambda x: float(x)
    )
    update_count_values = sorted(
        filtered_df["Update Count"].unique(), key=lambda x: float(x)
    )

    # Set the categories for the categorical data to maintain order
    filtered_df["Threshold"] = pd.Categorical(
        filtered_df["Threshold"], categories=threshold_values, ordered=True
    )
    filtered_df["Update Count"] = pd.Categorical(
        filtered_df["Update Count"],
        categories=update_count_values,
        ordered=True,
    )

    # List of metrics to plot
    metrics = ["F1", "FAR", "Samples Added", "Updates"]
    titles = [
        "F1",
        "FAR (per day)",
        # "Samples Added (Minutes per day)",
        "Labeling Cost (Minutes labeld per day)",
        "Computation Cost (Updates per day)",
    ]
    if detailed:
        metrics = ["F1", "FAR", "Recall", "Precision"]
        titles = ["F1", "FAR", "Recall", "Precision"]

    color_bar_titles = {
        "F1": "F1",
        "FAR": "FAR",
        "Recall": "Recall",
        "Precision": "Precision",
        "Samples Added": "Minutes",
        "Updates": "Updates",
    }
    if plot_shape == "22":
        rows = 2
        cols = 2
        column_widths = [0.45, 0.45]
        row_heights = [0.4, 0.4]
        horizontal_spacing = 0.15
        vertical_spacing = 0.15
    elif plot_shape == "14":
        rows = 1
        cols = 4
        column_widths = [0.2, 0.2, 0.2, 0.2]
        row_heights = [1]
        horizontal_spacing = 0.05
        vertical_spacing = 0.05
    # Create subplots with increased spacing
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles,
        horizontal_spacing=horizontal_spacing,
        vertical_spacing=vertical_spacing,
        column_widths=column_widths,
        row_heights=row_heights,
    )

    # For each metric, create a heatmap
    for i, metric in enumerate(metrics):
        row = i // cols + 1
        col = i % cols + 1

        # Pivot the DataFrame to create a matrix for the heatmap
        pivot_table = filtered_df.pivot(
            index="Threshold", columns="Update Count", values=metric
        )

        # Reindex to ensure all combinations are represented, filling missing values with NaN
        pivot_table = pivot_table.reindex(
            index=threshold_values, columns=update_count_values
        )

        # Prepare the axes
        x_values = pivot_table.columns.tolist()
        y_values = pivot_table.index.tolist()

        # Prepare the z-values (metric values)
        z_values = pivot_table.values

        # Prepare text annotations
        z_text = [
            [
                f"{val:.2f}" if val is not None and not np.isnan(val) else ""
                for val in row_vals
            ]
            for row_vals in z_values
        ]

        # Reverse colorscale for metrics where lower is better
        if metric in ["FAR", "Samples Added", "Updates"]:
            colorscale = colors.sequential.Viridis[
                ::-1
            ]  # Reverse the colorscale
        else:
            colorscale = colors.sequential.Viridis

        # Adjust colorbar position and size based on subplot position
        if plot_shape == "22":
            colorbar_x = 0.45 if col == 1 else 1.02  # Adjust x position
            colorbar_y = 1.0 - ((row - 1) * 0.55) - 0.2  # Adjust y position
            colorbar_len = 0.5  # Fraction of subplot height

        if plot_shape == "14":
            colorbar_x = 0.262 * col - 0.05  # Adjust based on columns
            colorbar_y = 0.5  # Place colorbars on top for better visibility
            colorbar_len = 1  # Fraction of subplot height

        colorbar_thickness = 20  # In pixels

        # Create the heatmap
        heatmap = go.Heatmap(
            x=x_values,
            y=y_values,
            z=z_values,
            text=z_text,  # Display values inside cells
            texttemplate="%{text}",  # Format of the text inside cells
            textfont={"color": "white"},
            colorscale=colorscale,
            # colorbar=dict(
            #     title=color_bar_titles[metric],
            #     x=colorbar_x,
            #     y=colorbar_y,
            #     len=colorbar_len,
            #     thickness=colorbar_thickness,
            #     xanchor="left",
            #     yanchor="middle",
            # ),
            hovertemplate="Update Count: %{x}<br>Threshold: %{y}<br>"
            + metric
            + ": %{z:.2f}<extra></extra>",
            zmin=np.nanmin(z_values),
            zmax=np.nanmax(z_values),
            xgap=1,  # Gap between cells
            ygap=1,
            showscale=(
                False if plot_shape == "14" else True
            ),  # Ensure each heatmap has its own colorbar
        )

        # Add the heatmap to the figure
        fig.add_trace(heatmap, row=row, col=col)

        # Update axes labels and tick formatting
        fig.update_xaxes(
            title_text="Update Count", row=row, col=col, type="category"
        )

        if plot_shape == "22" or (plot_shape == "14" and col == 1):
            fig.update_yaxes(
                title_text="Threshold", row=row, col=col, type="category"
            )
        # fig.update_yaxes(
        #     title_text="Threshold", row=row, col=col, type="category"
        # )

    # Update layout
    fig.update_layout(
        # title="Heatmaps of Metrics Across Threshold and Update Count",
        font=dict(size=18),  # Increase general font size for the entire plot
        width=2400 if plot_shape == "14" else 1200,  # Wider for 1x4 layout
        height=500 if plot_shape == "14" else 900,
        showlegend=False,
    )
    # Update the font size of the subplot titles
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(size=20)
    # # Adjust margins
    # if plot_shape == "22":
    #     fig.update_layout(margin=dict(l=80, r=80, t=80, b=80))
    # elif plot_shape == "14":
    #     fig.update_layout(margin=dict(l=50, r=50, t=50, b=50))

    # Show the plot
    fig.show()


def plot_heatmaps_paper_2(
    selected_df,
    only_addS=False,
    detailed=False,
    plot_shape="22",
    text_color_thresholds=None,
):
    # Example thresholds — adjust as needed
    if text_color_thresholds is None:
        text_color_thresholds = {
            "F1": 65.5,
            "FAR": 2,
            "Samples Added": 7,
            "Updates": 9,
        }

    font_size = 32

    if only_addS:
        filtered_df = selected_df[selected_df["AddS"] == "AddS"]
    else:
        filtered_df = selected_df.copy()

    # Treat Threshold and Update Count as strings (categorical)
    filtered_df["Threshold"] = filtered_df["Threshold"].astype(str)
    filtered_df["Update Count"] = filtered_df["Update Count"].astype(str)

    # Sort thresholds numerically (but keep as string)
    threshold_values = sorted(
        filtered_df["Threshold"].unique(), key=lambda x: float(x)
    )
    update_count_values = sorted(
        filtered_df["Update Count"].unique(), key=lambda x: float(x)
    )

    # Enforce that DataFrame categories have this sorted order
    filtered_df["Threshold"] = pd.Categorical(
        filtered_df["Threshold"], categories=threshold_values, ordered=True
    )
    filtered_df["Update Count"] = pd.Categorical(
        filtered_df["Update Count"],
        categories=update_count_values,
        ordered=True,
    )

    # Metrics
    metrics = ["F1", "FAR", "Samples Added", "Updates"]
    titles = [
        "F1",
        "FAR (per day)",
        "Labeling Cost (Minutes labeled per day)",
        "Computation Cost (Updates per day)",
    ]
    if detailed:
        metrics = ["F1", "FAR", "Recall", "Precision"]
        titles = ["F1", "FAR", "Recall", "Precision"]

    color_bar_titles = {
        "F1": "F1",
        "FAR": "FAR",
        "Recall": "Recall",
        "Precision": "Precision",
        "Samples Added": "Minutes",
        "Updates": "Updates",
    }

    # Subplot layout
    if plot_shape == "22":
        rows = 2
        cols = 2
        column_widths = [0.45, 0.45]
        row_heights = [0.4, 0.4]
        horizontal_spacing = 0.15
        vertical_spacing = 0.15
    elif plot_shape == "14":
        rows = 1
        cols = 4
        column_widths = [0.2, 0.2, 0.2, 0.2]
        row_heights = [1]
        horizontal_spacing = 0.05
        vertical_spacing = 0.05

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles,
        horizontal_spacing=horizontal_spacing,
        vertical_spacing=vertical_spacing,
        column_widths=column_widths,
        row_heights=row_heights,
    )

    # Loop over each metric
    for i, metric in enumerate(metrics):
        row = i // cols + 1
        col = i % cols + 1

        # Pivot to create a matrix
        pivot_table = filtered_df.pivot(
            index="Threshold", columns="Update Count", values=metric
        )
        pivot_table = pivot_table.reindex(
            index=threshold_values, columns=update_count_values
        )

        x_values = pivot_table.columns.tolist()
        y_values = pivot_table.index.tolist()
        z_values = pivot_table.values

        # Reverse colorscale for metrics where lower is better
        if metric in ["FAR", "Samples Added", "Updates"]:
            colorscale = colors.sequential.Viridis[::-1]
        else:
            colorscale = colors.sequential.Viridis

        # Position colorbar
        if plot_shape == "22":
            colorbar_x = 0.45 if col == 1 else 1.02
            colorbar_y = 1.0 - ((row - 1) * 0.55) - 0.2
            colorbar_len = 0.5
        else:  # plot_shape == "14"
            colorbar_x = 0.262 * col - 0.05
            colorbar_y = 0.5
            colorbar_len = 1

        # Create heatmap (no built-in text)
        heatmap = go.Heatmap(
            x=x_values,
            y=y_values,
            z=z_values,
            colorscale=colorscale,
            hovertemplate=(
                "Update Count: %{x}<br>Threshold: %{y}<br>"
                + metric
                + ": %{z:.2f}<extra></extra>"
            ),
            zmin=np.nanmin(z_values),
            zmax=np.nanmax(z_values),
            xgap=1,
            ygap=1,
            showscale=(False if plot_shape == "14" else True),
            colorbar=dict(
                title=color_bar_titles.get(metric, metric),
                x=colorbar_x,
                y=colorbar_y,
                len=colorbar_len,
                thickness=20,
                xanchor="left",
                yanchor="middle",
            ),
        )
        fig.add_trace(heatmap, row=row, col=col)

        # Force the x-axis and y-axis to be categorical in the correct order
        subplot_index = (row - 1) * cols + col
        xref = "x" if subplot_index == 1 else f"x{subplot_index}"
        yref = "y" if subplot_index == 1 else f"y{subplot_index}"

        fig.update_xaxes(
            title_text="Update Count",
            row=row,
            col=col,
            type="category",
            categoryorder="array",
            categoryarray=x_values,  # ensure the same order as pivot
        )
        fig.update_xaxes(
            title_text="Update Threshold",
            title_font=dict(color="black", size=font_size),
            tickfont=dict(color="black"),
            row=row,
            col=col,
            type="category",
            categoryorder="array",
            categoryarray=x_values,
        )
        # Only label y-axis on the first column (or if you prefer, do it for each)
        if plot_shape == "22" or (plot_shape == "14" and col == 1):
            title_text = "Entropy Threshold"

        else:
            title_text = ""
        fig.update_yaxes(
            title_text=title_text,
            title_font=dict(color="black", size=font_size),
            tickfont=dict(color="black"),
            row=row,
            col=col,
            type="category",
            categoryorder="array",
            categoryarray=y_values,
        )

        # Now add the custom text annotations in the center of each cell
        for yi, y_val in enumerate(y_values):
            for xi, x_val in enumerate(x_values):
                # print(f"yi: {yi}, y_val: {y_val} xi: {xi} x_val: {x_val}")
                val = z_values[yi][xi]
                if val is None or np.isnan(val):
                    continue
                text_str = f"{val:.2f}"
                # Decide color
                if metric == "F1":
                    ann_color = (
                        "black"
                        if val >= text_color_thresholds["F1"]
                        else "white"
                    )
                else:
                    # If no threshold for this metric, default to white
                    threshold = text_color_thresholds.get(metric, None)
                    if threshold is not None:
                        ann_color = "black" if val <= threshold else "white"
                    else:
                        ann_color = "white"
                # print(type(val), val, metric, text_str, ann_color)

                fig.add_annotation(
                    x=xi,
                    y=yi,
                    text=text_str,
                    font=dict(color=ann_color, size=font_size),
                    showarrow=False,
                    xref=xref,
                    yref=yref,
                    # Center the text in each cell
                    xanchor="center",
                    yanchor="middle",
                )

    fig.update_layout(
        font=dict(size=font_size, family="Times New Roman"),
        width=2400 if plot_shape == "14" else 1200,
        height=500 if plot_shape == "14" else 900,
        showlegend=False,
    )
    # # Increase font size for subplot titles
    for annotation in fig["layout"]["annotations"]:
        if "text" in annotation:
            annotation["font"]["size"] = font_size
            annotation["font"]["color"] = "black"
    fig.show()


def plot_all_metrics_by_neighborhood(selected_df, only_addS=False):
    """
    Create a 1x4 subplot figure showing box plots for the metrics:
      - F1
      - FAR
      - Samples Added (renamed to 'Labeling Cost')
      - Updates (renamed to 'Computation Cost')

    Each subplot plots the distribution of the given metric for the Neighborhood
    hyperparameter. The Neighborhood values are converted to strings so that the
    x‑axis is treated as categorical. The x‑axis range is forced to tightly fit the
    number of categories so that the boxes appear wider.

    Parameters:
      - selected_df: pd.DataFrame with your data.
      - only_addS: If True, filter the data for only 'AddS' experiments.
    """
    font_size = 36
    # Define the metrics and subplot titles
    metrics = ["F1", "FAR", "Samples Added", "Updates"]
    subplot_titles = []
    for metric in metrics:
        if metric == "Samples Added":
            subplot_titles.append("Labeling Cost")
        elif metric == "Updates":
            subplot_titles.append("Computation Cost")
        else:
            subplot_titles.append(metric)

    # Create a 1x4 subplot figure
    fig = make_subplots(
        rows=1, cols=4, subplot_titles=subplot_titles, horizontal_spacing=0.07
    )

    # Loop over metrics to create each subplot
    for i, metric in enumerate(metrics):
        # Filter data if needed
        if only_addS:
            filtered_df = selected_df[selected_df["AddS"] == "AddS"]
        else:
            filtered_df = selected_df.copy()

        # Set display names for the metric
        if metric == "F1":
            metric_show = "F1"
            y_axis_title = "F1 (%)"
        elif metric == "Samples Added":
            metric_show = "Labeling Cost"
            y_axis_title = "Minutes labeled per day"
        elif metric == "Updates":
            metric_show = "Computation Cost"
            y_axis_title = "Updates per day"
        elif metric == "FAR":
            metric_show = "FAR"
            y_axis_title = "Alarms per day"
        else:
            metric_show = metric
            y_axis_title = metric

        # Prepare data: Convert Neighborhood to numeric, then to string for a categorical axis
        df_neighborhood = filtered_df[["Neighborhood", metric]].copy()
        df_neighborhood.rename(columns={"Neighborhood": "Value"}, inplace=True)
        df_neighborhood["Value"] = pd.to_numeric(
            df_neighborhood["Value"], errors="coerce"
        ).astype("Int64")
        df_neighborhood = df_neighborhood.dropna(subset=["Value"])
        df_neighborhood["Value_cat"] = df_neighborhood["Value"].astype(str)

        # Get the sorted unique categorical Neighborhood values
        unique_values = sorted(df_neighborhood["Value"].unique())
        if len(unique_values) == 2:
            df_neighborhood.loc[
                df_neighborhood["Value_cat"] == "15", "Value_cat"
            ] = "1"
            df_neighborhood.loc[df_neighborhood["Value"] == 15, "Value"] = 1
        unique_values = sorted(df_neighborhood["Value"].unique())

        unique_categories = [str(val) for val in unique_values]

        # Assign a color to each category
        color_sequence = px.colors.qualitative.Plotly
        value_colors = {
            cat: color_sequence[j % len(color_sequence)]
            for j, cat in enumerate(unique_categories)
        }

        # Create a box trace for each Neighborhood category
        for cat in unique_categories:
            df_val = df_neighborhood[df_neighborhood["Value_cat"] == cat]
            df_val["Value_cat"] = "Without" if cat == "0" else "With"
            # df_val["Value_cat"] = (
            #     "Without\nNeighborhood" if cat == "0" else "With\nNeighborhood"
            # )
            # print(df_val["Value_cat"])
            trace = go.Box(
                y=df_val[metric],
                x=df_val["Value_cat"],
                name=cat,
                marker_color=value_colors[cat],  # Color for outlier points
                # fillcolor=value_colors[cat],      # Solid fill color for the box
                # line=dict(color=value_colors[cat]), # Border color for the box
                # boxpoints="all",
                boxpoints=False,
                jitter=0.5,
                pointpos=-1.8,
                marker=dict(size=3),
                showlegend=False,
                width=0.5,
                hovertemplate=(
                    "Neighborhood: %{x}<br>"
                    + f"{metric_show}: "
                    + "%{y:.2f}<extra></extra>"
                ),
            )
            fig.add_trace(trace, row=1, col=i + 1)

        # Update the x‑axis for the subplot:
        # Force the axis range to tightly cover the categories.
        n_categories = len(unique_categories)
        fig.update_xaxes(
            title_text="Neighborhood",
            categoryorder="array",
            categoryarray=unique_categories,
            type="category",
            # range=[-0.5, n_categories - 0.5],
            row=1,
            col=i + 1,
        )
        # Update the y‑axis title for the subplot
        fig.update_yaxes(title_text=y_axis_title, row=1, col=i + 1)

    # Update overall layout settings
    fig.update_layout(
        font=dict(
            size=font_size, family="Times New Roman"
        ),  # Increase general font size for the entire plot
        boxmode="group",
        boxgap=0,  # No gap between groups
        boxgroupgap=0,  # No gap between boxes within a group
        width=1800,  # Adjust overall figure width as needed
        height=600,
        margin=dict(l=50, r=50, t=50, b=50),
        # title_text="Metric Distributions for Neighborhood",
    )

    # Update the font size of the subplot titles
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(size=font_size, family="Times New Roman")

    fig.show()


def plot_all_metrics_by_neighborhood_matplotlib(selected_df, only_addS=False):
    font_size = 32

    # Define metrics and their display titles
    metrics = [
        ("F1", "F1 (%)"),
        ("FAR", "Alarms per day"),
        ("Samples Added", "Minutes per day"),
        ("Updates", "Updates per day"),
    ]
    titles = ["F1", "FAR", "Labeling Cost", "Computation Cost"]

    # Filter data if needed
    df = selected_df.copy()
    if only_addS:
        df = df[df["AddS"] == "AddS"]

    # Create figure and axes
    fig, axes = plt.subplots(1, 4, figsize=(20, 6), facecolor="white")

    for idx, ((metric, y_label), title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]

        # Prepare data
        df_metric = df[["Neighborhood", metric]].copy()
        df_metric["Neighborhood"] = pd.to_numeric(
            df_metric["Neighborhood"], errors="coerce"
        ).astype("Int64")
        df_metric.dropna(subset=["Neighborhood"], inplace=True)
        df_metric["Neighborhood"] = df_metric["Neighborhood"].astype(str)

        # Optional label remapping
        df_metric["Neighborhood"] = df_metric["Neighborhood"].replace(
            {"0": "Without", "1": "With", "15": "With"}
        )

        # Get sorted unique categories
        categories = sorted(
            df_metric["Neighborhood"].unique(),
            key=lambda x: (x != "Without", x),
        )

        # Collect data for each category
        data = [
            df_metric[df_metric["Neighborhood"] == cat][metric]
            for cat in categories
        ]

        # Plot boxplot
        bplot = ax.boxplot(data, patch_artist=True, widths=0.5)

        # Assign colors
        colors = ["#1f77b4", "#ff7f0e"]
        for patch, color in zip(bplot["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("black")
        for element in ["whiskers", "caps", "medians"]:
            for line in bplot[element]:
                line.set_color("black")

        # Set axis labels and title
        ax.set_title(title, fontsize=font_size, fontname="Times New Roman")
        ax.set_ylabel(y_label, fontsize=font_size)
        ax.set_xlabel("Neighborhood", fontsize=font_size)
        ax.set_xticks(np.arange(1, len(categories) + 1))
        ax.set_xticklabels(categories, fontsize=font_size)
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()


def plot_all_metrics_by_neighborhood_violin(selected_df, only_addS=False):
    """
    Create a 1x4 subplot figure showing violin plots for the metrics:
      - F1
      - FAR
      - Samples Added (renamed to 'Labeling Cost')
      - Updates (renamed to 'Computation Cost')

    Each subplot plots the distribution of the given metric for the Neighborhood
    hyperparameter. The Neighborhood values are converted to strings so that the
    x‑axis is treated as categorical. The x‑axis range is forced to tightly fit the
    number of categories so that the violins appear wider.

    Parameters:
      - selected_df: pd.DataFrame with your data.
      - only_addS: If True, filter the data for only 'AddS' experiments.
    """
    # Define the metrics and subplot titles
    metrics = ["F1", "FAR", "Samples Added", "Updates"]
    subplot_titles = []
    for metric in metrics:
        if metric == "Samples Added":
            subplot_titles.append("Labeling Cost")
        elif metric == "Updates":
            subplot_titles.append("Computation Cost")
        else:
            subplot_titles.append(metric)

    # Create a 1x4 subplot figure
    fig = make_subplots(
        rows=1, cols=4, subplot_titles=subplot_titles, horizontal_spacing=0.05
    )

    # Loop over metrics to create each subplot
    for i, metric in enumerate(metrics):
        # Filter data if needed
        if only_addS:
            filtered_df = selected_df[selected_df["AddS"] == "AddS"]
        else:
            filtered_df = selected_df.copy()

        # Set display names for the metric
        if metric == "Samples Added":
            metric_show = "Labeling Cost"
            y_axis_title = "Labeling Cost (Minutes labeled per day)"
        elif metric == "Updates":
            metric_show = "Computation Cost"
            y_axis_title = "Computation Cost (Updates per day)"
        else:
            metric_show = metric
            y_axis_title = metric

        # Prepare data: Convert Neighborhood to numeric, then to string for a categorical axis
        df_neighborhood = filtered_df[["Neighborhood", metric]].copy()
        df_neighborhood.rename(columns={"Neighborhood": "Value"}, inplace=True)
        df_neighborhood["Value"] = pd.to_numeric(
            df_neighborhood["Value"], errors="coerce"
        ).astype("Int64")
        df_neighborhood = df_neighborhood.dropna(subset=["Value"])
        df_neighborhood["Value_cat"] = df_neighborhood["Value"].astype(str)

        # Get the sorted unique categorical Neighborhood values
        unique_values = sorted(df_neighborhood["Value"].unique())
        if len(unique_values) == 2:
            df_neighborhood.loc[
                df_neighborhood["Value_cat"] == "15", "Value_cat"
            ] = "1"
            df_neighborhood.loc[df_neighborhood["Value"] == 15, "Value"] = 1
        unique_values = sorted(df_neighborhood["Value"].unique())
        unique_categories = [str(val) for val in unique_values]

        # Assign a color to each category
        color_sequence = px.colors.qualitative.Plotly
        value_colors = {
            cat: color_sequence[j % len(color_sequence)]
            for j, cat in enumerate(unique_categories)
        }

        # Create a violin trace (with embedded box plot and no dots) for each Neighborhood category
        for cat in unique_categories:
            df_val = df_neighborhood[df_neighborhood["Value_cat"] == cat]
            trace = go.Violin(
                y=df_val[metric],
                x=df_val["Value_cat"],
                name=cat,
                marker_color=value_colors[cat],
                points=False,  # Remove individual dots
                box=dict(
                    visible=True, width=0.15
                ),  # Display an embedded box plot with reduced width
                showlegend=False,
                hovertemplate=(
                    "Neighborhood: %{x}<br>"
                    + f"{metric_show}: "
                    + "%{y:.2f}<extra></extra>"
                ),
            )
            fig.add_trace(trace, row=1, col=i + 1)

        # Update the x‑axis for the subplot:
        fig.update_xaxes(
            title_text="Neighborhood (Minutes)",
            categoryorder="array",
            categoryarray=unique_categories,
            type="category",
            row=1,
            col=i + 1,
        )
        # Update the y‑axis title for the subplot
        fig.update_yaxes(title_text=y_axis_title, row=1, col=i + 1)
        fig.update_xaxes(showline=True, linecolor="black", linewidth=1)
        fig.update_yaxes(showline=True, linecolor="black", linewidth=1)

    # Update overall layout settings
    fig.update_layout(
        font=dict(
            size=28, family="Times New Roman"
        ),  # Increase general font size for the entire plot
        width=1800,
        height=600,
        margin=dict(l=50, r=50, t=50, b=50),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    # Update the font size of the subplot titles
    for annotation in fig["layout"]["annotations"]:
        annotation["font"] = dict(size=20)

    fig.show()


def plot_metric_with_error_bars_vs_noadds(selected_df, metric_name):
    # List of valid metrics
    valid_metrics = ["F1", "FAR", "Samples Added", "Updates"]

    if metric_name not in valid_metrics:
        print(f"Invalid metric name. Please choose from {valid_metrics}.")
        return

    # Prepare DataFrames for each hyperparameter
    # For Threshold
    df_threshold = selected_df[["Threshold", "AddS", metric_name]].copy()
    df_threshold["Hyperparameter"] = "Threshold"
    df_threshold.rename(columns={"Threshold": "Value"}, inplace=True)
    df_threshold["Value"] = df_threshold["Value"].astype(str)

    # For Neighborhood
    df_neighborhood = selected_df[["Neighborhood", "AddS", metric_name]].copy()
    df_neighborhood["Hyperparameter"] = "Neighborhood"
    df_neighborhood.rename(columns={"Neighborhood": "Value"}, inplace=True)
    df_neighborhood["Value"] = (
        df_neighborhood["Value"].astype(str) + " (Neighborhood)"
    )

    # For Update Count
    df_update_count = selected_df[["Update Count", "AddS", metric_name]].copy()
    df_update_count["Hyperparameter"] = "Update Count"
    df_update_count.rename(columns={"Update Count": "Value"}, inplace=True)
    df_update_count["Value"] = (
        df_update_count["Value"].astype(str) + " (Update Count)"
    )

    # Combine all DataFrames into one
    df_combined = pd.concat(
        [df_threshold, df_neighborhood, df_update_count], ignore_index=True
    )

    # Assign hyperparameter order
    hyperparameter_order = ["Threshold", "Neighborhood", "Update Count"]

    # Prepare the data for plotting
    box_traces = []
    color_sequence = (
        px.colors.qualitative.Plotly
    )  # Choose any color sequence you like
    value_colors = {}  # To keep track of colors assigned to each 'Value'

    # Get all unique values across hyperparameters
    unique_values = df_combined["Value"].unique()
    unique_AddS = df_combined["AddS"].unique()

    # Assign colors to each unique AddS value
    AddS_colors = {"AddS": "blue", "No AddS": "red"}

    # Define the order of values for each hyperparameter
    value_orders = {}
    for hp in hyperparameter_order:
        df_hp = df_combined[df_combined["Hyperparameter"] == hp]
        values = df_hp["Value"].unique()
        if hp == "Neighborhood":
            values = values[::-1]  # Reverse the order for 'Neighborhood'
        value_orders[hp] = values

    # Create box plots for each hyperparameter value, grouped by AddS
    for hp in hyperparameter_order:
        df_hp = df_combined[df_combined["Hyperparameter"] == hp]
        values = sorted(value_orders[hp])
        for val in values:
            df_val = df_hp[df_hp["Value"] == val]
            for addS_status in ["AddS", "No AddS"]:
                df_status = df_val[df_val["AddS"] == addS_status]
                if not df_status.empty:
                    box_traces.append(
                        go.Box(
                            y=df_status[metric_name],
                            x=[f"{val}"] * len(df_status),
                            name=f"{val} - {addS_status}",
                            marker_color=AddS_colors[addS_status],
                            boxpoints=False,  # Remove scatter points
                            showlegend=True,
                            width=0.6,  # Make the boxes wider
                            hovertemplate=(
                                "Hyperparameter: " + hp + "<br>"
                                "Value: " + val + "<br>"
                                "AddS: " + addS_status + "<br>"
                                f"{metric_name}: " + "%{y:.2f}<extra></extra>"
                            ),
                        )
                    )

    # Create the figure
    fig = go.Figure(data=box_traces)

    # Update layout
    fig.update_layout(
        boxmode="group",
        boxgap=0.1,  # Reduce gap between boxes within a group
        boxgroupgap=0.1,  # Reduce gap between groups
        title=f"{metric_name} Distribution per Hyperparameter Value with AddS Comparison",
        yaxis_title=f"{metric_name}"
        + (" (%)" if metric_name in ["Samples Added", "Updates"] else ""),
        xaxis_title="Hyperparameter Value",
        legend_title="Value - AddS Status",
        width=1000,
        height=600,
    )

    # Update x-axis to show all hyperparameter values
    fig.update_xaxes(tickangle=45)

    # Show the plot
    fig.show()


def plot_hp_with_error_bars_vs_noadds(selected_df, hyperparameter_name):
    # List of valid hyperparameters
    valid_hyperparameters = ["Threshold", "Neighborhood", "Update Count"]

    if hyperparameter_name not in valid_hyperparameters:
        print(
            f"Invalid hyperparameter name. Please choose from {valid_hyperparameters}."
        )
        return

    # Prepare DataFrame for the specified hyperparameter
    df_hp = selected_df[
        [hyperparameter_name, "AddS", "F1", "FAR", "Samples Added", "Updates"]
    ].copy()
    df_hp["Value"] = df_hp[hyperparameter_name].astype(str)

    # List of metrics
    metrics = ["F1", "FAR", "Samples Added", "Updates"]

    # Create subplots: 2 rows, 2 columns
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=2, subplot_titles=metrics)

    # Assign colors to AddS status
    AddS_colors = {"AddS": "blue", "No AddS": "red"}

    # Define the order of values for the hyperparameter
    values = df_hp["Value"].unique()
    if hyperparameter_name == "Neighborhood":
        values = sorted(values, reverse=True)  # Reverse order if needed
    else:
        values = sorted(values)

    # Create box plots for each metric
    for i, metric in enumerate(metrics):
        row = i // 2 + 1
        col = i % 2 + 1

        for val in values:
            df_val = df_hp[df_hp["Value"] == val]
            for addS_status in ["AddS", "No AddS"]:
                df_status = df_val[df_val["AddS"] == addS_status]
                if not df_status.empty:
                    fig.add_trace(
                        go.Box(
                            y=df_status[metric],
                            x=[f"{val}"] * len(df_status),
                            name=f"{val} - {addS_status}",
                            marker_color=AddS_colors[addS_status],
                            boxpoints=False,  # Remove scatter points
                            showlegend=(i == 0),  # Show legend only once
                            width=0.6,
                            hovertemplate=(
                                "Value: " + val + "<br>"
                                "AddS: " + addS_status + "<br>"
                                f"{metric}: " + "%{y:.2f}<extra></extra>"
                            ),
                        ),
                        row=row,
                        col=col,
                    )

        # Update x-axis and y-axis labels
        fig.update_xaxes(title_text=hyperparameter_name, row=row, col=col)
        fig.update_yaxes(
            title_text=metric
            + (" (%)" if metric in ["Samples Added", "Updates"] else ""),
            row=row,
            col=col,
        )

    # Update layout
    fig.update_layout(
        title=f"Metrics Distribution per {hyperparameter_name} Value with AddS Comparison",
        width=1000,
        height=800,
    )

    # Show the plot
    fig.show()
