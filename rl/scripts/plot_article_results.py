#!/usr/bin/env python3
"""Generate only the nonredundant figures selected for the article."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.plot_three_dataset_results import Plotter, empirical_cdf, inputs, load_tables


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=root / "configs/plots_three_datasets.json")
    parser.add_argument("--output-dir", type=Path, default=root / "results/plots")
    parser.add_argument("--run-root", type=Path, default=root / "results/paper_v1_20_100_runs/run_20260914_083256")
    parser.add_argument("--run-60-root", type=Path, default=root / "results/comparison_60_runs/run_20260908_111704")
    parser.add_argument(
        "--run-40-80-root",
        type=Path,
        default=root / "results/evaluation_40_80_runs/run_20261019_093346",
    )
    return parser.parse_args()


def panel_position(index: int) -> tuple[int, int]:
    """Return the position of a density panel in the five-column row."""
    return 1, index + 1


def five_panel_subplots(datasets: list[int]) -> go.Figure:
    """Create one compact row containing all five UE-density panels."""
    return make_subplots(
        rows=1,
        cols=5,
        subplot_titles=[f"{ues} UEs" for ues in datasets],
        horizontal_spacing=0.025,
    )


def add_shared_x_label(plotter: Plotter, fig: go.Figure, text: str) -> None:
    """Add one centered x-axis label below a multipanel figure."""
    fig.add_annotation(
        x=0.5,
        y=-0.18,
        xref="paper",
        yref="paper",
        text=text,
        showarrow=False,
        font={"size": plotter.style.get("label_size", 17)},
    )


def add_method_bars(plotter: Plotter, fig: go.Figure, frame: pd.DataFrame, column: str,
                    *, row: int, col: int, scale: float = 1.0, log_floor: float | None = None,
                    showlegend: bool = False) -> None:
    for method in plotter.order(frame["method"]):
        group = frame.loc[frame["method"].eq(method)].sort_values("dataset_ues")
        values = pd.to_numeric(group[column], errors="coerce") * scale
        displayed = values.clip(lower=log_floor) if log_floor is not None else values
        fig.add_trace(go.Bar(
            x=group["dataset_ues"], y=displayed, name=plotter.label(method),
            legendgroup=method, showlegend=showlegend,
            marker={"color": plotter.color(method)},
            customdata=np.column_stack([values]),
            hovertemplate="%{x} UEs<br>%{customdata[0]:.5g}<extra></extra>",
        ), row=row, col=col)


def figure_performance(plotter: Plotter, summary: pd.DataFrame) -> str:
    datasets = sorted(summary["dataset_ues"].unique().tolist())
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Effective spectral efficiency", "Service unavailability"])
    for method in plotter.order(summary["method"]):
        group = summary.loc[summary["method"].eq(method)].sort_values("dataset_ues")
        emphasis = 1.35 if method == "ppo_proposed" else 1.0
        line = plotter.line(method)
        line["width"] *= emphasis
        marker = plotter.marker(method)
        marker["size"] *= emphasis
        marker["line"] = {"color": plotter.color(method), "width": 1.5}
        if method != "ppo_proposed":
            marker["color"] = "white"
        fig.add_trace(go.Scatter(
            x=group["dataset_ues"], y=group["serving_esbps_mean_all"], mode="lines+markers",
            name=plotter.label(method), legendgroup=method, line=line, marker=marker,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=group["dataset_ues"], y=group["unavailability"] * 100, mode="lines+markers",
            name=plotter.label(method), legendgroup=method, showlegend=False,
            line=line, marker=marker,
        ), row=1, col=2)
    fig.update_xaxes(title_text="Number of UEs", tickvals=datasets, row=1, col=1)
    fig.update_xaxes(title_text="Number of UEs", tickvals=datasets, row=1, col=2)
    fig.update_yaxes(title_text="Mean effective SE", row=1, col=1)
    fig.update_yaxes(title_text="Unavailability (%)", type="log", row=1, col=2)
    plotter.layout(fig, "Performance and scalability")
    return plotter.save(fig, "01_performance_scalability")


def figure_cdf(plotter: Plotter, directory: Path) -> tuple[str, dict[str, float]]:
    per_ue = pd.read_csv(directory / "per_ue.csv")
    percentile = float(plotter.config["data"].get("cdf_percentile", 5))
    probability = percentile / 100.0
    p5: dict[str, float] = {}
    fig = go.Figure()
    for method in plotter.order(per_ue["method"]):
        values = pd.to_numeric(
            per_ue.loc[per_ue["method"].eq(method), "serving_esbps_mean_all"], errors="coerce"
        ).dropna()
        x, y = empirical_cdf(values)
        value = float(np.quantile(values.to_numpy(dtype=float), probability))
        p5[method] = value
        legend = f"{plotter.label(method)} (P{percentile:g}={value:.3f})"
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=legend, legendgroup=method,
                                 line=plotter.line(method)))
        fig.add_trace(go.Scatter(
            x=[value], y=[probability], mode="markers", name=legend,
            legendgroup=method, showlegend=False,
            marker={**plotter.marker(method), "size": plotter.style.get("marker_size", 9) + 3,
                    "line": {"color": "white", "width": 1}},
        ))
    fig.add_hline(y=probability, line_dash="dash", line_color="rgba(0,0,0,0.55)",
                  annotation_text=f"P{percentile:g}", annotation_position="top left")
    fig.update_xaxes(title_text="Mean effective SE per UE")
    fig.update_yaxes(title_text="Empirical CDF")
    plotter.layout(fig, "Per UE effective spectral efficiency, 100 UEs")
    return plotter.save(fig, "02_effective_es_cdf_100_ues"), p5


def figure_handover_reliability(plotter: Plotter, summary: pd.DataFrame) -> str:
    scale = float(plotter.config["data"].get("events_per_ue_steps", 1000))
    frame = summary.copy()
    frame["hof_rate"] = frame["hof_count"] / frame["ue_steps"] * scale
    methods = plotter.order(frame["method"])
    datasets = sorted(frame["dataset_ues"].unique().tolist())
    labels = [plotter.label(method) for method in methods]
    indexed = frame.set_index(["method", "dataset_ues"])
    hof = np.array([[float(indexed.loc[(method, ues), "hof_rate"]) for ues in datasets]
                    for method in methods])
    success = np.array([[float(indexed.loc[(method, ues), "cho_success_rate"]) * 100
                         for ues in datasets] for method in methods])

    fig = make_subplots(rows=1, cols=2, subplot_titles=[
        f"HOF / {scale:g} UE steps", "CHO success rate (%)"
    ], horizontal_spacing=0.16)
    fig.add_trace(go.Heatmap(
        z=np.log10(1.0 + hof), x=datasets, y=labels,
        text=[[f"{value:.2f}" for value in row] for row in hof], texttemplate="%{text}",
        textfont={"size": plotter.style["tick_size"], "color": "#243B5A"},
        colorscale=[[0.0, "#FFF5F0"], [0.45, "#FCBBA1"], [1.0, "#FB6A4A"]],
        showscale=False,
        hovertemplate="%{y}<br>%{x} UEs<br>HOF rate: %{text}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Heatmap(
        z=success, x=datasets, y=labels,
        text=[[f"{value:.1f}" for value in row] for row in success], texttemplate="%{text}",
        textfont={"size": plotter.style["tick_size"], "color": "#243B5A"},
        colorscale=[[0.0, "#F7FCF5"], [0.45, "#BAE4B3"], [1.0, "#31A354"]],
        zmin=0, zmax=100,
        showscale=False,
        hovertemplate="%{y}<br>%{x} UEs<br>CHO success: %{text}%<extra></extra>",
    ), row=1, col=2)
    fig.update_xaxes(title_text="Number of UEs", tickmode="array", tickvals=datasets)
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)), row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)),
                     showticklabels=False, row=1, col=2)
    plotter.layout(fig, "Handover reliability")
    return plotter.save(fig, "03_handover_reliability")


def figure_mobility_efficiency(plotter: Plotter, summary: pd.DataFrame) -> str:
    frame = summary.copy()
    successes = pd.to_numeric(frame["cho_success_count"], errors="coerce").replace(0, np.nan)
    frame["preparations_per_success"] = frame["preparation_changed_count"] / successes
    datasets = sorted(frame["dataset_ues"].unique().tolist())
    fig = five_panel_subplots(datasets)
    methods = plotter.order(frame["method"])
    y_values = {method: len(methods) - 1 - index for index, method in enumerate(methods)}
    for index, ues in enumerate(datasets):
        row, col = panel_position(index)
        group = frame.loc[frame["dataset_ues"].eq(ues)].set_index("method")
        panel_max = float(group["preparations_per_success"].max())
        for method in methods:
            value = float(group.loc[method, "preparations_per_success"])
            y = y_values[method]
            fig.add_shape(type="line", x0=0, x1=value, y0=y, y1=y,
                          line={"color": "rgba(80,80,80,0.28)", "width": 2}, row=row, col=col)
            fig.add_trace(go.Scatter(
                x=[value], y=[y], mode="markers+text", text=[f"{value:.1f}"],
                textposition="middle left" if value >= panel_max * 0.85 else "middle right",
                textfont={"size": plotter.style["tick_size"]},
                name=plotter.label(method), legendgroup=method, showlegend=False,
                marker={"color": plotter.color(method), "size": plotter.style["marker_size"] + 5,
                        "symbol": plotter.methods.get("markers", {}).get(method, "circle"),
                        "line": {"color": "white", "width": 1}},
            ), row=row, col=col)
        fig.update_xaxes(range=[0, panel_max * 1.12],
                         rangemode="tozero", row=row, col=col)
        show_method_labels = index == 0
        fig.update_yaxes(tickmode="array", tickvals=list(y_values.values()),
                         ticktext=[plotter.label(method) for method in methods]
                         if show_method_labels else [],
                         showticklabels=show_method_labels,
                         row=row, col=col)
    plotter.layout(fig, "Preparation overhead", height=480)
    add_shared_x_label(plotter, fig, "Preparation changes / successful CHO")
    fig.update_layout(margin={"l": 125, "r": 30, "t": 65, "b": 90})
    return plotter.save(fig, "04_mobility_efficiency")


def load_capacity_metrics(paths: dict[int, Path], summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for ues, directory in paths.items():
        transitions = pd.read_csv(
            directory / "transitions.csv",
            usecols=["method", "hof_target_capacity"],
            low_memory=False,
        )
        steps = pd.read_csv(directory / "steps.csv", usecols=["method", "time_idx", "sat_load_max_ratio"])
        ue_steps = summary.loc[summary["dataset_ues"].eq(ues)].set_index("method")["ue_steps"]
        for method, group in transitions.groupby("method"):
            capacity_hof = pd.to_numeric(group["hof_target_capacity"], errors="coerce").fillna(0).sum()
            method_steps = steps.loc[steps["method"].eq(method)]
            saturated = pd.to_numeric(method_steps["sat_load_max_ratio"], errors="coerce").ge(1.0).mean()
            rows.append({"dataset_ues": ues, "method": method,
                         "capacity_hof_count": float(capacity_hof),
                         "capacity_hof_rate": float(capacity_hof) / float(ue_steps.loc[method]) * 1000.0,
                         "saturated_timestamp_fraction": float(saturated)})
    return pd.DataFrame(rows)


def figure_capacity(plotter: Plotter, paths: dict[int, Path]) -> str:
    """Compare how broadly each policy distributes UEs across satellites.

    Capacity HOF is retained in the results table, but it is a poor plotting
    variable here because it is exactly zero for almost every method.  The
    number of active serving satellites exposes load concentration before a
    capacity failure occurs and therefore provides a more discriminating view.
    """
    datasets = sorted(paths)
    fig = five_panel_subplots(datasets)
    frames = {
        ues: pd.read_csv(directory / "steps.csv", usecols=["method", "active_satellites"])
        for ues, directory in paths.items()
    }
    methods = plotter.order(pd.concat(frames.values(), ignore_index=True)["method"])
    for index, ues in enumerate(datasets):
        row, col = panel_position(index)
        frame = frames[ues]
        for method in methods:
            values = pd.to_numeric(
                frame.loc[frame["method"].eq(method), "active_satellites"], errors="coerce"
            ).dropna()
            fig.add_trace(go.Box(
                x=values, y=[plotter.label(method)] * len(values), orientation="h",
                name=plotter.label(method),
                legendgroup=method, showlegend=False,
                line={"color": plotter.color(method), "width": plotter.style["line_width"]},
                fillcolor=plotter.color(method), opacity=0.72,
                boxpoints=False, quartilemethod="linear",
                hovertemplate="Active satellites: %{x}<extra></extra>",
            ), row=row, col=col)
        fig.update_xaxes(rangemode="tozero",
                         dtick=2, row=row, col=col)
        fig.update_yaxes(categoryorder="array",
                         categoryarray=[plotter.label(method) for method in reversed(methods)],
                         showticklabels=index == 0, row=row, col=col)
    fig.update_layout(boxmode="group")
    plotter.layout(fig, "Serving load distribution", height=480)
    add_shared_x_label(plotter, fig, "Active serving satellites")
    fig.update_layout(margin={"l": 125, "r": 30, "t": 65, "b": 90})
    return plotter.save(fig, "05_capacity_load_awareness")


def figure_handovers_per_ue(plotter: Plotter, paths: dict[int, Path]) -> str:
    """Show how successful CHO executions are distributed across UEs."""
    datasets = sorted(paths)
    fig = five_panel_subplots(datasets)
    frames = {
        ues: pd.read_csv(directory / "per_ue.csv", usecols=["method", "cho_success_count"])
        for ues, directory in paths.items()
    }
    methods = plotter.order(pd.concat(frames.values(), ignore_index=True)["method"])
    labels = [plotter.label(method) for method in methods]
    maximum_handover_count = max(
        pd.to_numeric(frame["cho_success_count"], errors="coerce").max()
        for frame in frames.values()
    )
    common_upper_bound = max(10.0, float(np.ceil(maximum_handover_count / 10.0) * 10.0))
    for index, ues in enumerate(datasets):
        row, col = panel_position(index)
        frame = frames[ues]
        for method in methods:
            values = pd.to_numeric(
                frame.loc[frame["method"].eq(method), "cho_success_count"], errors="coerce"
            ).dropna()
            fig.add_trace(go.Violin(
                x=values,
                y=[plotter.label(method)] * len(values),
                orientation="h",
                name=plotter.label(method),
                legendgroup=method,
                showlegend=False,
                line={"color": plotter.color(method), "width": plotter.style["line_width"]},
                fillcolor=plotter.color(method),
                opacity=0.72,
                box_visible=True,
                meanline_visible=True,
                points=False,
                spanmode="hard",
                hovertemplate="Successful CHOs: %{x}<extra></extra>",
            ), row=row, col=col)
        fig.update_xaxes(
            range=[0, common_upper_bound],
            tickmode="array",
            tickvals=list(np.arange(0, common_upper_bound + 1, 20)),
            row=row,
            col=col,
        )
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=list(reversed(labels)),
            showticklabels=index == 0,
            row=row,
            col=col,
        )
    fig.update_layout(violinmode="overlay", violingap=0.08)
    plotter.layout(fig, "Distribution of successful handovers per UE", height=480)
    add_shared_x_label(plotter, fig, "Successful CHOs per UE")
    fig.update_layout(margin={"l": 125, "r": 30, "t": 65, "b": 90})
    return plotter.save(fig, "06_handovers_per_ue_distribution")


def build_table(summary: pd.DataFrame, capacity: pd.DataFrame, p5_100: dict[str, float]) -> pd.DataFrame:
    table = summary.copy()
    table["effective_es_p5"] = np.nan
    for method, value in p5_100.items():
        table.loc[table["dataset_ues"].eq(100) & table["method"].eq(method), "effective_es_p5"] = value
    table["unavailability"] = 1.0 - table["service_availability"]
    table["hof_per_1000_ue_steps"] = table["hof_count"] / table["ue_steps"] * 1000.0
    table["preparations_per_success"] = table["preparation_changed_count"] / table["cho_success_count"].replace(0, np.nan)
    table["attempts_per_success"] = table["cho_execution_attempt_count"] / table["cho_success_count"].replace(0, np.nan)
    table = table.merge(capacity, on=["dataset_ues", "method"], how="left")
    return table[["dataset_ues", "method", "serving_esbps_mean_all", "effective_es_p5",
                  "service_availability", "unavailability", "cho_success_rate",
                  "hof_per_1000_ue_steps", "preparations_per_success", "attempts_per_success",
                  "capacity_hof_rate", "saturated_timestamp_fraction"]].sort_values(["dataset_ues", "method"])


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = args.output_dir.expanduser().resolve()
    paths = {key: value.resolve() for key, value in inputs(args).items()}
    plotter = Plotter(config, output)
    summary = load_tables(paths, "summary.csv")
    summary["unavailability"] = (1.0 - pd.to_numeric(summary["service_availability"], errors="coerce")).clip(lower=1e-8)

    generated = [figure_performance(plotter, summary)]
    cdf_path, p5 = figure_cdf(plotter, paths[100])
    generated.append(cdf_path)
    generated.append(figure_handover_reliability(plotter, summary))
    generated.append(figure_mobility_efficiency(plotter, summary))
    capacity = load_capacity_metrics(paths, summary)
    generated.append(figure_capacity(plotter, paths))
    generated.append(figure_handovers_per_ue(plotter, paths))

    table = build_table(summary, capacity, p5)
    table.to_csv(output / "article_results_table.csv", index=False)
    manifest = {"backend": "plotly", "format": "pdf", "config": str(config_path),
                "inputs": {str(k): str(v) for k, v in paths.items()},
                "figures": generated, "table": str(output / "article_results_table.csv")}
    (output / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"plots={output}")
    print(f"pdf_count={len(generated)}")


if __name__ == "__main__":
    main()
