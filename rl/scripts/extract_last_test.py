#!/usr/bin/env python3
"""
Extrai o último conjunto de métricas de teste de uma execução Sacred/EPyMARL.

Suporta os dois formatos mais comuns:

1) info.json
   {
       "test_return_mean": [...],
       "test_return_mean_T": [...],
       "test_serving_esbps_mean": [...],
       "test_serving_esbps_mean_T": [...]
   }

2) metrics.json
   {
       "test_return_mean": {
           "steps": [...],
           "timestamps": [...],
           "values": [...]
       }
   }

Uso:
    python extract_last_test.py \
        --run-dir results/sacred/qmix/ilcho_ntn/5

Ou:
    python extract_last_test.py \
        --info results/sacred/qmix/ilcho_ntn/5/info.json \
        --metrics results/sacred/qmix/ilcho_ntn/5/metrics.json \
        --output-dir extracted_last_test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


TEST_PREFIXES = ("test_",)
TIME_SUFFIXES = ("_T", "_t", "_steps", "_step")


def load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"O arquivo não contém um objeto JSON: {path}")

    return data


def is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def to_json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return value


def is_test_metric(name: str) -> bool:
    """
    Reconhece os nomes mais comuns usados pelo EPyMARL/Sacred.

    Exemplos:
        test_return_mean
        test_ep_length_mean
        test_serving_esbps_mean
        serving_esbps_test_mean
    """
    lowered = name.lower()

    if lowered.startswith(TEST_PREFIXES):
        return True

    return "_test_" in lowered or lowered.endswith("_test")


def is_time_key(name: str) -> bool:
    lowered = name.lower()
    return any(lowered.endswith(suffix.lower()) for suffix in TIME_SUFFIXES)


def find_info_time_key(info: Dict[str, Any], metric_name: str) -> Optional[str]:
    candidates = [
        f"{metric_name}_T",
        f"{metric_name}_t",
        f"{metric_name}_steps",
        f"{metric_name}_step",
    ]

    for candidate in candidates:
        if candidate in info:
            return candidate

    return None


def normalize_sequence(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value

    return [value]


def extract_from_info(
    info: Dict[str, Any],
) -> Dict[str, List[Tuple[Optional[int], Any]]]:
    """
    Converte info.json para:
        metric_name -> [(step, value), ...]
    """
    extracted: Dict[str, List[Tuple[Optional[int], Any]]] = {}

    for metric_name, raw_values in info.items():
        if is_time_key(metric_name):
            continue
        if not is_test_metric(metric_name):
            continue

        values = normalize_sequence(raw_values)
        if not values:
            continue

        time_key = find_info_time_key(info, metric_name)
        steps = normalize_sequence(info[time_key]) if time_key else []

        records: List[Tuple[Optional[int], Any]] = []

        for index, value in enumerate(values):
            step: Optional[int] = None

            if index < len(steps) and is_number(steps[index]):
                step = int(steps[index])

            records.append((step, value))

        extracted[metric_name] = records

    return extracted


def extract_from_metrics(
    metrics: Dict[str, Any],
) -> Dict[str, List[Tuple[Optional[int], Any]]]:
    """
    Converte metrics.json do Sacred para:
        metric_name -> [(step, value), ...]
    """
    extracted: Dict[str, List[Tuple[Optional[int], Any]]] = {}

    for metric_name, entry in metrics.items():
        if not is_test_metric(metric_name):
            continue

        if isinstance(entry, dict):
            values = normalize_sequence(entry.get("values", []))
            steps = normalize_sequence(entry.get("steps", []))
        elif isinstance(entry, list):
            # Alguns observers armazenam diretamente uma lista.
            values = entry
            steps = []
        else:
            values = [entry]
            steps = []

        if not values:
            continue

        records: List[Tuple[Optional[int], Any]] = []

        for index, value in enumerate(values):
            step: Optional[int] = None

            if index < len(steps) and is_number(steps[index]):
                step = int(steps[index])

            records.append((step, value))

        extracted[metric_name] = records

    return extracted


def merge_metric_records(
    info_records: Dict[str, List[Tuple[Optional[int], Any]]],
    metrics_records: Dict[str, List[Tuple[Optional[int], Any]]],
) -> Dict[str, List[Tuple[Optional[int], Any]]]:
    """
    Dá preferência ao metrics.json quando a métrica aparece nos dois arquivos,
    porque ele normalmente contém step/value explicitamente.
    """
    merged = dict(info_records)
    merged.update(metrics_records)
    return merged


def determine_last_test_step(
    records: Dict[str, List[Tuple[Optional[int], Any]]],
) -> Optional[int]:
    steps = [
        step
        for metric_records in records.values()
        for step, _ in metric_records
        if step is not None
    ]

    return max(steps) if steps else None


def select_last_record(
    records: List[Tuple[Optional[int], Any]],
    last_test_step: Optional[int],
) -> Tuple[Optional[int], Any]:
    if not records:
        return None, None

    if last_test_step is None:
        return records[-1]

    exact = [
        (step, value)
        for step, value in records
        if step == last_test_step
    ]
    if exact:
        return exact[-1]

    previous = [
        (step, value)
        for step, value in records
        if step is not None and step <= last_test_step
    ]
    if previous:
        return max(previous, key=lambda item: int(item[0]))

    # Métrica sem timestep explícito: usa o último valor registrado.
    return records[-1]


def build_last_test_summary(
    records: Dict[str, List[Tuple[Optional[int], Any]]],
) -> Dict[str, Any]:
    last_test_step = determine_last_test_step(records)

    metrics_summary: Dict[str, Dict[str, Any]] = {}

    for metric_name in sorted(records):
        step, value = select_last_record(
            records[metric_name],
            last_test_step,
        )

        metrics_summary[metric_name] = {
            "step": step,
            "value": value,
        }

    return {
        "last_test_step": last_test_step,
        "number_of_test_metrics": len(metrics_summary),
        "metrics": metrics_summary,
    }


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=to_json_safe,
        )


def write_csv(path: Path, summary: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["metric", "step", "value"],
        )
        writer.writeheader()

        for metric_name, metric_data in summary["metrics"].items():
            value = metric_data["value"]

            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)

            writer.writerow(
                {
                    "metric": metric_name,
                    "step": metric_data["step"],
                    "value": value,
                }
            )


def print_summary(summary: Dict[str, Any]) -> None:
    print("\nÚltimo teste encontrado")
    print("=" * 80)
    print("Step:", summary["last_test_step"])
    print("Número de métricas:", summary["number_of_test_metrics"])
    print("-" * 80)

    for metric_name, metric_data in summary["metrics"].items():
        print(
            f"{metric_name:45s} "
            f"step={str(metric_data['step']):>10s} "
            f"value={metric_data['value']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Pasta Sacred que contém info.json e metrics.json.",
    )
    parser.add_argument(
        "--info",
        type=Path,
        default=None,
        help="Caminho explícito para info.json.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Caminho explícito para metrics.json ou metric.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Pasta onde serão salvos JSON e CSV.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    info_path = args.info
    metrics_path = args.metrics

    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()

        if info_path is None:
            info_path = run_dir / "info.json"

        if metrics_path is None:
            plural = run_dir / "metrics.json"
            singular = run_dir / "metric.json"

            if plural.exists():
                metrics_path = plural
            elif singular.exists():
                metrics_path = singular
            else:
                metrics_path = plural

        output_dir = (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else run_dir / "last_test"
        )
    else:
        if info_path is None and metrics_path is None:
            raise ValueError(
                "Forneça --run-dir ou pelo menos um entre --info/--metrics."
            )

        output_dir = (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else Path("last_test").resolve()
        )

    info_path = info_path.expanduser().resolve() if info_path else None
    metrics_path = (
        metrics_path.expanduser().resolve()
        if metrics_path
        else None
    )

    info = load_json(info_path)
    metrics = load_json(metrics_path)

    info_records = extract_from_info(info)
    metrics_records = extract_from_metrics(metrics)

    records = merge_metric_records(
        info_records=info_records,
        metrics_records=metrics_records,
    )

    if not records:
        raise RuntimeError(
            "Nenhuma métrica de teste foi encontrada. "
            "Verifique se as chaves começam com 'test_' e se o treinamento "
            "realmente executou avaliações periódicas."
        )

    summary = build_last_test_summary(records)

    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "last_test_summary.json"
    csv_path = output_dir / "last_test_summary.csv"

    write_json(json_path, summary)
    write_csv(csv_path, summary)
    print_summary(summary)

    print("\nArquivos gerados:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
