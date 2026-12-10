#!/usr/bin/env python3
"""Create publication-ready Plotly figures from the unified evaluation CSVs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path,
        default=root / "results/comparison_60_runs/run_20260908_111704/evaluation/all_methods",
    )
    parser.add_argument("--config", type=Path, default=root / "configs/plots_all_methods.json")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.expanduser().resolve().open(encoding="utf-8") as file:
        config = json.load(file)
    for section in ("style", "methods", "data", "plots"):
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Missing object {section!r} in {path}")
    return config


class PlotContext:
    def __init__(self, config: dict[str, Any], output: Path) -> None:
        self.config = config
        self.style = config["style"]
        self.methods = config["methods"]
        self.output = output
        output.mkdir(parents=True, exist_ok=True)

    def order(self, available: pd.Series | list[str]) -> list[str]:
        values = set(pd.Series(available).dropna().astype(str))
        preferred = [method for method in self.methods.get("order", []) if method in values]
        return preferred + sorted(values.difference(preferred))

    def label(self, method: str) -> str:
        return self.methods.get("labels", {}).get(method, method.replace("_", " ").title())

    def color(self, method: str) -> str:
        try:
            return self.methods["colors"][method]
        except KeyError as exc:
            raise ValueError(f"No fixed color configured for method {method!r}") from exc

    def dash(self, method: str) -> str:
        mapping = {"-": "solid", "--": "dash", "-.": "dashdot", ":": "dot"}
        return mapping.get(self.methods.get("line_styles", {}).get(method, "-"), "solid")

    def marker(self, method: str) -> str:
        mapping = {"o": "circle", "s": "square", "D": "diamond", "^": "triangle-up", "v": "triangle-down"}
        return mapping.get(self.methods.get("markers", {}).get(method, "o"), "circle")

    def layout(self, figure: go.Figure, title: str, height_scale: float = 1.0) -> None:
        style = self.style
        figure.update_layout(
            template=style.get("template", "plotly_white"),
            width=int(style.get("figure_width", 1200)),
            height=int(float(style.get("figure_height", 650)) * height_scale),
            font={"family": style.get("font_family", "Arial"), "size": style.get("font_size", 16)},
            title={"text": title if style.get("show_titles", True) else None,
                   "font": {"size": style.get("title_size", 22)}, "x": 0.5},
            legend={"font": {"size": style.get("legend_size", 14)},
                    "orientation": style.get("legend_orientation", "h"),
                    "x": 0.5, "xanchor": "center", "y": 1.02, "yanchor": "bottom"},
            showlegend=style.get("show_legend", True),
            margin={"l": 85, "r": 35, "t": 105 if style.get("show_titles", True) else 65, "b": 95},
            boxmode="group",
        )
        grid = style.get("show_grid", True)
        axis = {"showgrid": grid, "gridcolor": style.get("grid_color", "rgba(0,0,0,0.12)"),
                "title_font": {"size": style.get("label_size", 16)},
                "tickfont": {"size": style.get("tick_size", 13)}}
        figure.update_xaxes(**axis)
        figure.update_yaxes(**axis)

    def save(self, figure: go.Figure, name: str) -> None:
        for extension in self.style.get("save_formats", ["pdf"]):
            target = self.output / f"{name}.{extension.lower()}"
            if extension.lower() == "html":
                figure.write_html(target, include_plotlyjs="cdn")
            else:
                figure.write_image(target, format=extension.lower(), scale=float(self.style.get("export_scale", 1)))


def grouped_bars(ctx: PlotContext, frame: pd.DataFrame, metrics: list[tuple[str, str, float]], name: str, title: str) -> None:
    methods = ctx.order(frame["method"])
    indexed = frame.set_index("method")
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[label for _, label, _ in metrics])
    for column_index, (column, label, scale) in enumerate(metrics, start=1):
        fig.add_trace(go.Bar(
            x=[ctx.label(method) for method in methods],
            y=[float(indexed.loc[method, column]) * scale for method in methods],
            marker={"color": [ctx.color(method) for method in methods], "line": {"color": "black", "width": 0.5}},
            showlegend=False, hovertemplate="%{x}<br>%{y:.4g}<extra></extra>",
        ), row=1, col=column_index)
        fig.update_yaxes(title_text=label, row=1, col=column_index)
        fig.update_xaxes(tickangle=-35, row=1, col=column_index)
    ctx.layout(fig, title)
    ctx.save(fig, name)


def plot_summary_quality(ctx: PlotContext, frame: pd.DataFrame, cfg: dict[str, Any]) -> None:
    grouped_bars(ctx, frame, [
        ("service_availability", "Availability (%)", 100),
        ("serving_esbps_mean_all", "Mean effective ES", 1),
        ("cho_success_rate", "CHO success (%)", 100),
    ], "01_summary_quality", cfg.get("title", "Overall quality metrics"))


def plot_event_counts(ctx: PlotContext, frame: pd.DataFrame, cfg: dict[str, Any]) -> None:
    grouped_bars(ctx, frame, [
        ("cho_execution_attempt_count", "CHO attempts", 1),
        ("cho_success_count", "CHO successes", 1),
        ("hof_count", "HOF count", 1),
        ("outage_count", "Outage count", 1),
        ("preparation_changed_count", "Preparation changes", 1),
    ], "02_event_counts", cfg.get("title", "Transition event totals"))


def rolling(series: pd.Series, window: int) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").rolling(max(1, window), min_periods=1).mean()


def plot_temporal_quality(ctx: PlotContext, steps: pd.DataFrame, cfg: dict[str, Any]) -> None:
    window = int(ctx.config["data"].get("rolling_window", 20))
    metrics = [("service_availability", "Availability (%)", 100),
               ("serving_esbps_mean_all", "Mean effective ES", 1)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09)
    for method in ctx.order(steps["method"]):
        group = steps.loc[steps["method"].eq(method)].sort_values("time_idx")
        for row, (column, label, scale) in enumerate(metrics, start=1):
            fig.add_trace(go.Scatter(x=group["time_idx"], y=rolling(group[column], window) * scale,
                mode="lines", name=ctx.label(method), legendgroup=method, showlegend=row == 1,
                line={"color": ctx.color(method), "dash": ctx.dash(method), "width": ctx.style.get("line_width", 2.5)}), row=row, col=1)
            fig.update_yaxes(title_text=label, row=row, col=1)
    fig.update_xaxes(title_text="Time index", row=2, col=1)
    ctx.layout(fig, f"{cfg.get('title', 'Metrics over time')} (rolling window={window})", 1.35)
    ctx.save(fig, "03_temporal_quality")


def plot_load_balance(ctx: PlotContext, steps: pd.DataFrame, cfg: dict[str, Any]) -> None:
    window = int(ctx.config["data"].get("rolling_window", 20))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
    for method in ctx.order(steps["method"]):
        group = steps.loc[steps["method"].eq(method)].sort_values("time_idx")
        for row, column in ((1, "sat_load_max_ratio"), (2, "active_satellites")):
            fig.add_trace(go.Scatter(x=group["time_idx"], y=rolling(group[column], window), mode="lines",
                name=ctx.label(method), legendgroup=method, showlegend=row == 1,
                line={"color": ctx.color(method), "dash": ctx.dash(method), "width": ctx.style.get("line_width", 2.5)}), row=row, col=1)
    fig.update_yaxes(title_text="Maximum load ratio", row=1, col=1)
    fig.update_yaxes(title_text="Active satellites", row=2, col=1)
    fig.update_xaxes(title_text="Time index", row=2, col=1)
    ctx.layout(fig, cfg.get("title", "Satellite load balance over time"))
    ctx.save(fig, "04_load_balance")


def plot_per_ue(ctx: PlotContext, frame: pd.DataFrame, cfg: dict[str, Any]) -> None:
    methods = ctx.order(frame["method"])
    metrics = [("service_availability", "Availability per UE (%)", 100),
               ("serving_esbps_mean_all", "Mean effective ES per UE", 1)]
    fig = make_subplots(rows=1, cols=2, subplot_titles=[label for _, label, _ in metrics])
    for column_index, (column, label, scale) in enumerate(metrics, start=1):
        for method in methods:
            values = pd.to_numeric(frame.loc[frame["method"].eq(method), column], errors="coerce") * scale
            fig.add_trace(go.Box(y=values, name=ctx.label(method), marker_color=ctx.color(method),
                fillcolor=ctx.color(method), line_color=ctx.color(method), boxpoints=False,
                legendgroup=method, showlegend=column_index == 1), row=1, col=column_index)
        fig.update_yaxes(title_text=label, row=1, col=column_index)
        fig.update_xaxes(tickangle=-35, row=1, col=column_index)
    ctx.layout(fig, cfg.get("title", "Distribution across UEs"))
    ctx.save(fig, "05_per_ue_distribution")


def plot_ue_timeline(ctx: PlotContext, transitions: pd.DataFrame, cfg: dict[str, Any]) -> None:
    ue = str(ctx.config["data"].get("track_ue", "tn0"))
    data = transitions.loc[transitions["agent"].astype(str).eq(ue)].copy()
    if data.empty:
        raise ValueError(f"Configured track_ue={ue!r} is not present in transitions.csv")
    methods = ctx.order(data["method"])
    events = (("cho_success", "CHO success", "triangle-up", "#2ca02c"),
              ("hof", "HOF", "x", "#d62728"), ("outage", "Outage", "x-thin", "#000000"))
    for method in methods:
        group = data.loc[data["method"].eq(method)].sort_values("time_idx")
        has_prepared = group["prepared_target"].notna().any()
        rows = 2 if has_prepared else 1
        row_heights = [0.62, 0.38] if has_prepared else [1.0]
        subtitles = ["Serving satellite and transition events"]
        if has_prepared:
            subtitles.append("Prepared target — markers indicate changes")
        fig = make_subplots(
            rows=rows, cols=1, shared_xaxes=True,
            row_heights=row_heights, subplot_titles=subtitles,
            vertical_spacing=0.12 if has_prepared else 0.0,
        )
        fig.add_trace(go.Scatter(x=group["time_idx"], y=group["serving_sat"], mode="lines", name="Serving",
            line={"color": ctx.color(method), "width": ctx.style.get("line_width", 2.5), "shape": "hv"},
            legendgroup="serving"), row=1, col=1)
        for event, label, symbol, color in events:
            event_rows = group.loc[pd.to_numeric(group[event], errors="coerce").fillna(0).ne(0)]
            fig.add_trace(go.Scatter(x=event_rows["time_idx"], y=event_rows["serving_sat"], mode="markers", name=label,
                marker={"symbol": symbol, "color": color, "size": ctx.style.get("event_marker_size", 9)},
                legendgroup=event), row=1, col=1)
        if has_prepared:
            prepared = group.loc[group["prepared_target"].notna()].copy()
            changed = prepared["prepared_target"].ne(prepared["prepared_target"].shift())
            fig.add_trace(go.Scatter(
                x=prepared["time_idx"], y=prepared["prepared_target"], mode="lines", name="Prepared",
                line={"color": ctx.color(method), "width": ctx.style.get("line_width", 2.5), "shape": "hv"},
                legendgroup="prepared",
            ), row=2, col=1)
            fig.add_trace(go.Scatter(
                x=prepared.loc[changed, "time_idx"], y=prepared.loc[changed, "prepared_target"],
                mode="markers", name="Preparation change",
                marker={"symbol": "diamond-open", "color": ctx.color(method),
                        "size": ctx.style.get("event_marker_size", 9), "line": {"width": 2}},
                legendgroup="preparation_change",
            ), row=2, col=1)
        fig.update_xaxes(title_text="Time index", row=rows, col=1)
        ctx.layout(
            fig,
            f"{cfg.get('title', 'Serving and prepared satellite timeline')} — {ctx.label(method)} — {ue}",
            float(cfg.get("height_scale", 1.15 if has_prepared else 0.85)),
        )
        safe_method = "".join(character if character.isalnum() or character in "-_" else "_" for character in method)
        ctx.save(fig, f"06_ue_timeline_{safe_method}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    config = load_config(args.config)
    output = args.output_dir.expanduser().resolve() if args.output_dir else input_dir.parent / "plots"
    ctx = PlotContext(config, output)
    jobs: list[tuple[str, Callable[..., None], pd.DataFrame]] = [
        ("summary_quality", plot_summary_quality, pd.read_csv(input_dir / "summary.csv")),
        ("event_counts", plot_event_counts, pd.read_csv(input_dir / "summary.csv")),
        ("temporal_quality", plot_temporal_quality, pd.read_csv(input_dir / "steps.csv")),
        ("load_balance", plot_load_balance, pd.read_csv(input_dir / "steps.csv")),
        ("per_ue_distribution", plot_per_ue, pd.read_csv(input_dir / "per_ue.csv")),
        ("ue_timeline", plot_ue_timeline, pd.read_csv(input_dir / "transitions.csv", low_memory=False)),
    ]
    generated: list[str] = []
    for key, function, frame in jobs:
        plot_config = config["plots"].get(key, {})
        if plot_config.get("enabled", True):
            function(ctx, frame, plot_config)
            generated.append(key)
    (output / "plot_manifest.json").write_text(json.dumps({
        "input_dir": str(input_dir), "config": str(args.config.expanduser().resolve()),
        "backend": "plotly", "generated": generated,
        "formats": config["style"].get("save_formats", ["pdf"]),
        "method_colors": config["methods"].get("colors", {}),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"plots={output}")
    print(f"generated={','.join(generated)}")


if __name__ == "__main__":
    main()
