#!/usr/bin/env python3
"""Generate publication-ready Plotly PDFs for multiple UE-density results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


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


class Plotter:
    def __init__(self, config: dict[str, Any], output: Path) -> None:
        self.config = config
        self.style = config["style"]
        self.methods = config["methods"]
        self.output = output
        output.mkdir(parents=True, exist_ok=True)

    def enabled(self, key: str) -> bool:
        return bool(self.config["plots"].get(key, {}).get("enabled", True))

    def title(self, key: str) -> str:
        return str(self.config["plots"].get(key, {}).get("title", key.replace("_", " ").title()))

    def order(self, values: pd.Series) -> list[str]:
        available = set(values.dropna().astype(str))
        preferred = [x for x in self.methods["order"] if x in available]
        return preferred + sorted(available.difference(preferred))

    def label(self, method: str) -> str:
        return self.methods["labels"].get(method, method)

    def color(self, method: str) -> str:
        if method not in self.methods["colors"]:
            raise ValueError(f"No fixed color configured for {method!r}")
        return self.methods["colors"][method]

    def line(self, method: str) -> dict[str, Any]:
        return {"color": self.color(method), "width": self.style["line_width"],
                "dash": self.methods.get("dashes", {}).get(method, "solid")}

    def marker(self, method: str) -> dict[str, Any]:
        return {"color": self.color(method), "size": self.style["marker_size"],
                "symbol": self.methods.get("markers", {}).get(method, "circle")}

    def layout(self, fig: go.Figure, title: str, *, height: int | None = None) -> None:
        show_title = bool(self.style.get("show_titles", True))
        fig.update_layout(
            template=self.style.get("template", "plotly_white"),
            width=int(self.style.get("figure_width", 1100)),
            height=height or int(self.style.get("figure_height", 650)),
            font={"family": self.style.get("font_family", "Arial"), "size": self.style.get("font_size", 16)},
            title={"text": title if show_title else None, "x": 0.5,
                   "font": {"size": self.style.get("title_size", 20)}},
            legend={"orientation": self.style.get("legend_orientation", "h"), "x": 0.5,
                    "xanchor": "center", "y": 1.02, "yanchor": "bottom",
                    "font": {"size": self.style.get("legend_size", 14)}},
            showlegend=bool(self.style.get("show_legend", True)),
            margin={"l": 90, "r": 30, "t": 105 if show_title else 65, "b": 80},
        )
        axis = {"showgrid": bool(self.style.get("show_grid", True)),
                "gridcolor": self.style.get("grid_color", "rgba(0,0,0,0.12)"),
                "title_font": {"size": self.style.get("label_size", 17)},
                "tickfont": {"size": self.style.get("tick_size", 14)}}
        fig.update_xaxes(**axis)
        fig.update_yaxes(**axis)

    def save(self, fig: go.Figure, relative: str) -> str:
        path = self.output / f"{relative}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(path, format="pdf", scale=float(self.style.get("export_scale", 1.0)))
        return str(path)


def inputs(args: argparse.Namespace) -> dict[int, Path]:
    return {
        20: args.run_root / "resultsns3_20/evaluation/all_methods",
        40: args.run_40_80_root / "resultsns3_40/all_methods",
        60: args.run_60_root / "evaluation/all_methods",
        80: args.run_40_80_root / "resultsns3_80/all_methods",
        100: args.run_root / "resultsns3_100/evaluation/all_methods",
    }


def load_tables(paths: dict[int, Path], filename: str) -> pd.DataFrame:
    frames = []
    for ues, directory in paths.items():
        path = directory / filename
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, low_memory=False)
        frame["dataset_ues"] = ues
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def global_bars(plotter: Plotter, summary: pd.DataFrame, column: str, y_title: str,
                key: str, *, scale: float = 1.0, log_y: bool = False) -> list[str]:
    if not plotter.enabled(key):
        return []
    fig = go.Figure()
    for method in plotter.order(summary["method"]):
        group = summary.loc[summary["method"].eq(method)].sort_values("dataset_ues")
        fig.add_trace(go.Bar(
            x=group["dataset_ues"], y=pd.to_numeric(group[column], errors="coerce") * scale,
            name=plotter.label(method), marker={"color": plotter.color(method)},
            hovertemplate="%{x} UEs<br>%{y:.5g}<extra></extra>",
        ))
    fig.update_xaxes(title_text="Number of UEs", tickmode="array", tickvals=sorted(summary["dataset_ues"].unique()))
    fig.update_yaxes(title_text=y_title, type="log" if log_y else "linear")
    plotter.layout(fig, plotter.title(key))
    return [plotter.save(fig, f"global/{key}")]


def plot_event_rates(plotter: Plotter, summary: pd.DataFrame) -> list[str]:
    key = "global_event_rates"
    if not plotter.enabled(key):
        return []
    metrics = [("hof_count", "HOF"), ("outage_count", "Outage"),
               ("cho_success_count", "Successful CHO")]
    normalizer = float(plotter.config["data"].get("events_per_ue_steps", 1000))
    fig = make_subplots(rows=1, cols=3, subplot_titles=[x[1] for x in metrics])
    for index, (column, label) in enumerate(metrics):
        row, col = 1, index + 1
        for method in plotter.order(summary["method"]):
            group = summary.loc[summary["method"].eq(method)].sort_values("dataset_ues")
            rate = pd.to_numeric(group[column], errors="coerce") / group["ue_steps"] * normalizer
            fig.add_trace(go.Bar(x=group["dataset_ues"], y=rate,
                name=plotter.label(method), legendgroup=method, showlegend=index == 0,
                marker={"color": plotter.color(method)}), row=row, col=col)
        fig.update_yaxes(title_text=f"{label} / {normalizer:g} UE steps", row=row, col=col)
        fig.update_xaxes(title_text="Number of UEs", tickmode="array", tickvals=[20, 60, 100], row=row, col=col)
    plotter.layout(fig, plotter.title(key), height=650)
    return [plotter.save(fig, "global/global_event_rates")]


def plot_mobility_overhead(plotter: Plotter, summary: pd.DataFrame) -> list[str]:
    key = "global_mobility_overhead"
    if not plotter.enabled(key):
        return []
    metrics = [("preparation_changed_count", "Preparation changes"),
               ("cho_execution_attempt_count", "CHO attempts"),
               ("cho_success_count", "Successful CHO")]
    normalizer = float(plotter.config["data"].get("events_per_ue_steps", 1000))
    fig = make_subplots(rows=1, cols=3, subplot_titles=[x[1] for x in metrics])
    for col, (column, label) in enumerate(metrics, start=1):
        for method in plotter.order(summary["method"]):
            group = summary.loc[summary["method"].eq(method)].sort_values("dataset_ues")
            y = pd.to_numeric(group[column], errors="coerce") / group["ue_steps"] * normalizer
            fig.add_trace(go.Bar(x=group["dataset_ues"], y=y,
                name=plotter.label(method), legendgroup=method, showlegend=col == 1,
                marker={"color": plotter.color(method)}), row=1, col=col)
        fig.update_yaxes(title_text=f"Events / {normalizer:g} UE steps", row=1, col=col)
        fig.update_xaxes(title_text="Number of UEs", tickvals=[20, 60, 100], row=1, col=col)
    plotter.layout(fig, plotter.title(key), height=650)
    return [plotter.save(fig, "global/global_mobility_overhead")]


def empirical_cdf(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float))
    return x, np.arange(1, len(x) + 1, dtype=float) / max(len(x), 1)


def plot_dataset_quality(plotter: Plotter, ues: int, directory: Path) -> list[str]:
    outputs: list[str] = []
    steps = pd.read_csv(directory / "steps.csv")
    per_ue = pd.read_csv(directory / "per_ue.csv")
    if plotter.enabled("quality_violin"):
        figures = [
            ("service_availability", "Availability (%)", 100.0, "availability_violin"),
            ("serving_esbps_mean_all", "Mean effective ES", 1.0, "effective_es_violin"),
        ]
        for column, y_label, scale, filename in figures:
            fig = go.Figure()
            for method in plotter.order(steps["method"]):
                group = steps.loc[steps["method"].eq(method)].sort_values("time_idx")
                values = pd.to_numeric(group[column], errors="coerce") * scale
                fig.add_trace(go.Violin(
                    x=[plotter.label(method)] * len(values), y=values,
                    name=plotter.label(method), legendgroup=method,
                    line={"color": plotter.color(method)}, fillcolor=plotter.color(method),
                    opacity=0.70, box_visible=True, meanline_visible=True,
                    points=False, showlegend=False,
                ))
            fig.update_xaxes(title_text="Method", tickangle=-25)
            fig.update_yaxes(title_text=y_label)
            plotter.layout(fig, f"{plotter.title('quality_violin')}: {y_label} ({ues} UEs)")
            outputs.append(plotter.save(fig, f"{ues}_ues/{filename}"))

    if plotter.enabled("per_ue_cdf"):
        fig = go.Figure()
        percentile = float(plotter.config["data"].get("cdf_percentile", 5))
        probability = percentile / 100.0
        for method in plotter.order(per_ue["method"]):
            group = per_ue.loc[per_ue["method"].eq(method)]
            values = pd.to_numeric(group["serving_esbps_mean_all"], errors="coerce").dropna()
            x, y = empirical_cdf(values)
            percentile_value = float(np.quantile(values.to_numpy(dtype=float), probability))
            legend = f"{plotter.label(method)} (P{percentile:g}={percentile_value:.3f})"
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=legend, legendgroup=method,
                                    line=plotter.line(method)))
            fig.add_trace(go.Scatter(
                x=[percentile_value], y=[probability], mode="markers",
                marker={**plotter.marker(method), "size": plotter.style.get("marker_size", 9) + 3,
                        "line": {"color": "white", "width": 1}},
                name=legend, legendgroup=method, showlegend=False,
                hovertemplate=f"{plotter.label(method)}<br>P{percentile:g}={percentile_value:.4f}<extra></extra>",
            ))
        fig.add_hline(
            y=probability, line_dash="dash", line_color="rgba(0,0,0,0.55)", line_width=1.5,
            annotation_text=f"P{percentile:g}", annotation_position="top left",
        )
        fig.update_xaxes(title_text="Mean effective ES per UE")
        fig.update_yaxes(title_text="Empirical CDF")
        plotter.layout(fig, f"{plotter.title('per_ue_cdf')} ({ues} UEs)")
        outputs.append(plotter.save(fig, f"{ues}_ues/per_ue_cdf"))
    return outputs


def plot_timelines(plotter: Plotter, ues: int, directory: Path) -> list[str]:
    if not plotter.enabled("ue_timeline"):
        return []
    ue = str(plotter.config["data"].get("track_ue", "tn0"))
    transitions = pd.read_csv(directory / "transitions.csv", low_memory=False)
    data = transitions.loc[transitions["agent"].astype(str).eq(ue)].copy()
    outputs: list[str] = []
    for method in plotter.order(data["method"]):
        group = data.loc[data["method"].eq(method)].sort_values("time_idx")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                            subplot_titles=["Serving satellite", "Prepared target"])
        fig.add_trace(go.Scatter(x=group["time_idx"], y=group["serving_sat"], mode="lines",
            name="Serving", line={**plotter.line(method), "shape": "hv"}), row=1, col=1)
        prepared = group.loc[group["prepared_target"].notna()]
        fig.add_trace(go.Scatter(x=prepared["time_idx"], y=prepared["prepared_target"], mode="lines",
            name="Prepared", line={**plotter.line(method), "shape": "hv"}), row=2, col=1)
        events = [("cho_success", "CHO success", "triangle-up", "#2CA02C"),
                  ("hof", "HOF", "x", "#D62728"), ("outage", "Outage", "circle-open", "#000000")]
        for column, label, symbol, color in events:
            selected = group.loc[pd.to_numeric(group[column], errors="coerce").fillna(0).ne(0)]
            fig.add_trace(go.Scatter(x=selected["time_idx"], y=selected["serving_sat"], mode="markers",
                name=label, marker={"symbol": symbol, "color": color,
                                    "size": plotter.style.get("event_marker_size", 10)}), row=1, col=1)
        fig.update_xaxes(title_text="Time index", row=2, col=1)
        fig.update_yaxes(title_text="Satellite", row=1, col=1)
        fig.update_yaxes(title_text="Satellite", row=2, col=1)
        plotter.layout(fig, f"{plotter.title('ue_timeline')}: {plotter.label(method)}, {ue}, {ues} UEs", height=850)
        outputs.append(plotter.save(fig, f"{ues}_ues/ue_timeline/{method}"))
    return outputs


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    paths = {key: value.resolve() for key, value in inputs(args).items()}
    output = args.output_dir.expanduser().resolve()
    plotter = Plotter(config, output)
    summary = load_tables(paths, "summary.csv")
    summary["unavailability"] = (1.0 - pd.to_numeric(summary["service_availability"], errors="coerce")).clip(lower=1e-8)

    generated: list[str] = []
    generated += global_bars(plotter, summary, "service_availability", "Availability (%)", "global_availability", scale=100)
    generated += global_bars(plotter, summary, "unavailability", "Unavailability", "global_unavailability", log_y=True)
    generated += global_bars(plotter, summary, "serving_esbps_mean_all", "Mean effective ES", "global_effective_es")
    generated += global_bars(plotter, summary, "cho_success_rate", "CHO success rate (%)", "global_cho_success", scale=100)
    generated += plot_event_rates(plotter, summary)
    generated += plot_mobility_overhead(plotter, summary)
    for ues, directory in paths.items():
        generated += plot_dataset_quality(plotter, ues, directory)
        generated += plot_timelines(plotter, ues, directory)

    summary.to_csv(output / "comparison_summary_three_datasets.csv", index=False)
    manifest = {"backend": "plotly", "format": "pdf", "config": str(config_path),
                "inputs": {str(k): str(v) for k, v in paths.items()},
                "method_colors": config["methods"]["colors"], "generated": generated}
    (output / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"plots={output}")
    print(f"pdf_count={len(generated)}")


if __name__ == "__main__":
    main()
