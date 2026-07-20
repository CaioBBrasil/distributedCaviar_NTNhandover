from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PATHLOSS_NAME = "output_Satpathloss.json"
UE_POS_NAME = "output_ue_positions.json"
SAT_POS_NAME = "output_sat_positions.json"


def logical_output_name(path: Path) -> str:
    """
    Agrupa arquivos equivalentes de múltiplas instâncias.

    Exemplos aceitos em uma mesma pasta:
      output_Satpathloss.json, output_Satpathloss_2 -> output_Satpathloss.json
      output_ue_positions.json, output_ue_positions_2 -> output_ue_positions.json
      output_sat_positions.json, output_sat_positions_2 -> output_sat_positions.json

    Em pastas instance_*, normalmente os nomes já são iguais, então o retorno
    fica igual ao nome original.
    """
    name = path.name

    if name.startswith("output_Satpathloss"):
        return PATHLOSS_NAME
    if name.startswith("output_ue_positions"):
        return UE_POS_NAME
    if name.startswith("output_sat_positions"):
        return SAT_POS_NAME

    # Caso genérico: remove sufixo _N antes da extensão ou no fim do nome.
    stem = path.stem
    suffix = path.suffix
    stem = re.sub(r"_\d+$", "", stem)
    if suffix:
        return stem + suffix
    return re.sub(r"_\d+$", "", name)


def timestamp_key(value: Any, precision: int) -> float:
    return round(float(value), precision)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido em {path}:{line_no}: {exc}") from exc


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def discover_input_files(root_dir: Path) -> Dict[str, List[Path]]:
    """
    Descobre arquivos para merge.

    Modo 1: root_dir contém instance_0, instance_1, ...
      - agrupa arquivos pelo nome lógico.

    Modo 2: root_dir contém arquivos diretamente
      - agrupa nomes com sufixo, como output_ue_positions_2.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Diretório de entrada não encontrado: {root_dir}")

    instance_dirs = sorted(
        [p for p in root_dir.iterdir() if p.is_dir() and p.name.startswith("instance_")],
        key=lambda p: int(p.name.split("_")[-1]),
    )

    files_by_name: Dict[str, List[Path]] = defaultdict(list)

    if instance_dirs:
        for inst in instance_dirs:
            for file in sorted(inst.iterdir()):
                if file.is_file():
                    files_by_name[logical_output_name(file)].append(file)
    else:
        for file in sorted(root_dir.iterdir()):
            if file.is_file() and file.name.startswith("output_"):
                files_by_name[logical_output_name(file)].append(file)

    if not files_by_name:
        raise RuntimeError(f"Nenhum arquivo de saída encontrado em {root_dir}")

    return dict(files_by_name)


def merge_raw_files(files_by_name: Dict[str, List[Path]], raw_dir: Path) -> Dict[str, int]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    for logical_name, files in sorted(files_by_name.items()):
        out_path = raw_dir / logical_name
        line_count = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for src in files:
                with src.open("r", encoding="utf-8") as fin:
                    for line in fin:
                        line = line.rstrip()
                        if line:
                            fout.write(line + "\n")
                            line_count += 1
        counts[logical_name] = line_count

    return counts


def load_alignment_data(
    files_by_name: Dict[str, List[Path]],
    precision: int,
) -> Tuple[
    Dict[float, List[Dict[str, Any]]],
    Dict[float, List[Dict[str, Any]]],
    Dict[float, List[Dict[str, Any]]],
    Dict[str, List[Dict[str, Any]]],
    Dict[float, float],
]:
    pathloss_by_ts: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    uepos_by_ts: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    satpos_by_ts: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    passthrough_by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    canonical_ts_values: Dict[float, List[float]] = defaultdict(list)

    for logical_name, files in files_by_name.items():
        for src in files:
            for row in read_jsonl(src):
                if "timestamp" not in row:
                    passthrough_by_name[logical_name].append(row)
                    continue

                key = timestamp_key(row["timestamp"], precision)
                canonical_ts_values[key].append(float(row["timestamp"]))

                if logical_name == PATHLOSS_NAME:
                    pathloss_by_ts[key].append(row)
                elif logical_name == UE_POS_NAME:
                    depos = row
                    uepos_by_ts[key].append(depos)
                elif logical_name == SAT_POS_NAME:
                    satpos_by_ts[key].append(row)
                else:
                    passthrough_by_name[logical_name].append(row)

    canonical_ts = {
        key: sorted(values)[0]
        for key, values in canonical_ts_values.items()
    }
    return pathloss_by_ts, uepos_by_ts, satpos_by_ts, passthrough_by_name, canonical_ts


def collect_expected_ues(
    pathloss_by_ts: Dict[float, List[Dict[str, Any]]],
    uepos_by_ts: Dict[float, List[Dict[str, Any]]],
) -> List[str]:
    names = set()

    for rows in pathloss_by_ts.values():
        for row in rows:
            ue_name = row.get("ue_name")
            if ue_name is not None:
                names.add(str(ue_name))

    for records in uepos_by_ts.values():
        for record in records:
            for node in record.get("nodes", []):
                name = node.get("name")
                if name is not None:
                    names.add(str(name))

    return sorted(names, key=natural_ue_key)


def natural_ue_key(name: str):
    match = re.match(r"([A-Za-z_\-]+)(\d+)$", str(name))
    if match:
        return (match.group(1), int(match.group(2)))
    return (str(name), -1)


def pathloss_ues_at(rows: List[Dict[str, Any]]) -> set[str]:
    return {str(row["ue_name"]) for row in rows if "ue_name" in row}


def candidate_counts_by_ue(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = Counter()
    for row in rows:
        if "ue_name" in row:
            counts[str(row["ue_name"])] += 1
    return dict(counts)


def ue_position_names_at(records: List[Dict[str, Any]]) -> set[str]:
    names = set()
    for record in records:
        for node in record.get("nodes", []):
            if "name" in node:
                names.add(str(node["name"]))
    return names


def infer_expected_candidates(pathloss_by_ts: Dict[float, List[Dict[str, Any]]]) -> Optional[int]:
    values: List[int] = []
    for rows in pathloss_by_ts.values():
        values.extend(candidate_counts_by_ue(rows).values())
    if not values:
        return None
    # Usa a moda; em caso de empate, pega o maior valor, pois normalmente
    # timestamps truncados no fim possuem menos candidatos.
    cnt = Counter(values)
    max_freq = max(cnt.values())
    modes = [value for value, freq in cnt.items() if freq == max_freq]
    return max(modes)


def valid_timestamps(
    pathloss_by_ts: Dict[float, List[Dict[str, Any]]],
    uepos_by_ts: Dict[float, List[Dict[str, Any]]],
    satpos_by_ts: Dict[float, List[Dict[str, Any]]],
    expected_ues: List[str],
    expected_candidates_per_ue: Optional[int],
    require_sat_positions: bool,
) -> Tuple[List[float], Dict[str, Any]]:
    expected_set = set(expected_ues)

    pathloss_valid = set()
    pathloss_drop_examples = []
    for key, rows in pathloss_by_ts.items():
        ues = pathloss_ues_at(rows)
        missing_ues = sorted(expected_set - ues, key=natural_ue_key)
        extra_ues = sorted(ues - expected_set, key=natural_ue_key)

        counts = candidate_counts_by_ue(rows)
        low_candidate_ues = []
        if expected_candidates_per_ue is not None:
            low_candidate_ues = sorted(
                [ue for ue in expected_ues if counts.get(ue, 0) < expected_candidates_per_ue],
                key=natural_ue_key,
            )

        if not missing_ues and not extra_ues and not low_candidate_ues:
            pathloss_valid.add(key)
        elif len(pathloss_drop_examples) < 20:
            pathloss_drop_examples.append(
                {
                    "timestamp_key": key,
                    "missing_ues": missing_ues[:20],
                    "extra_ues": extra_ues[:20],
                    "low_candidate_ues": low_candidate_ues[:20],
                    "min_candidates": min(counts.values()) if counts else 0,
                    "max_candidates": max(counts.values()) if counts else 0,
                }
            )

    uepos_valid = set()
    uepos_drop_examples = []
    for key, records in uepos_by_ts.items():
        names = ue_position_names_at(records)
        missing_ues = sorted(expected_set - names, key=natural_ue_key)
        extra_ues = sorted(names - expected_set, key=natural_ue_key)
        if not missing_ues and not extra_ues:
            uepos_valid.add(key)
        elif len(uepos_drop_examples) < 20:
            uepos_drop_examples.append(
                {
                    "timestamp_key": key,
                    "missing_ues": missing_ues[:20],
                    "extra_ues": extra_ues[:20],
                    "node_count": len(names),
                }
            )

    if satpos_by_ts and require_sat_positions:
        satpos_valid = set(satpos_by_ts.keys())
    else:
        satpos_valid = set(pathloss_valid | uepos_valid)

    valid = sorted(pathloss_valid & uepos_valid & satpos_valid)

    report = {
        "expected_ue_count": len(expected_ues),
        "expected_ues": expected_ues,
        "expected_candidates_per_ue": expected_candidates_per_ue,
        "pathloss_timestamps": len(pathloss_by_ts),
        "ue_position_timestamps": len(uepos_by_ts),
        "sat_position_timestamps": len(satpos_by_ts),
        "valid_pathloss_timestamps": len(pathloss_valid),
        "valid_ue_position_timestamps": len(uepos_valid),
        "valid_sat_position_timestamps": len(satpos_valid),
        "aligned_timestamps": len(valid),
        "pathloss_drop_examples": pathloss_drop_examples,
        "ue_position_drop_examples": uepos_drop_examples,
    }
    return valid, report


def merge_node_records(
    records: List[Dict[str, Any]],
    timestamp: float,
    expected_order: Optional[List[str]] = None,
) -> Dict[str, Any]:
    by_name: Dict[str, Dict[str, Any]] = {}
    times = []

    for record in records:
        if "time" in record:
            times.append(record["time"])
        for node in record.get("nodes", []):
            name = node.get("name")
            if name is not None:
                by_name[str(name)] = node

    if expected_order is None:
        names = sorted(by_name.keys())
    else:
        names = [name for name in expected_order if name in by_name]
        names.extend(sorted(set(by_name) - set(names)))

    out = {
        "nodes": [by_name[name] for name in names],
        "timestamp": float(timestamp),
    }
    if times:
        out["time"] = sorted(times)[0]
    return out


def sort_pathloss_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            natural_ue_key(str(row.get("ue_name", ""))),
            int(row.get("candidate_local_id", 10**9)),
            str(row.get("gnb_name", "")),
        ),
    )


def align_outputs(
    files_by_name: Dict[str, List[Path]],
    output_dir: Path,
    raw_dir: Optional[Path] = None,
    timestamp_precision: int = 6,
    expected_candidates_per_ue: Optional[int] = None,
    infer_candidates: bool = False,
    require_sat_positions: bool = True,
) -> Dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_counts = {}
    if raw_dir is not None:
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_counts = merge_raw_files(files_by_name, raw_dir)

    (
        pathloss_by_ts,
        uepos_by_ts,
        satpos_by_ts,
        passthrough_by_name,
        canonical_ts,
    ) = load_alignment_data(files_by_name, timestamp_precision)

    expected_ues = collect_expected_ues(pathloss_by_ts, uepos_by_ts)

    if expected_candidates_per_ue is None and infer_candidates:
        expected_candidates_per_ue = infer_expected_candidates(pathloss_by_ts)

    aligned_keys, report = valid_timestamps(
        pathloss_by_ts=pathloss_by_ts,
        uepos_by_ts=uepos_by_ts,
        satpos_by_ts=satpos_by_ts,
        expected_ues=expected_ues,
        expected_candidates_per_ue=expected_candidates_per_ue,
        require_sat_positions=require_sat_positions,
    )

    output_counts: Dict[str, int] = {}

    if pathloss_by_ts:
        def pathloss_rows() -> Iterable[Dict[str, Any]]:
            for key in aligned_keys:
                ts = canonical_ts[key]
                for row in sort_pathloss_rows(pathloss_by_ts[key]):
                    row = dict(row)
                    row["timestamp"] = float(ts)
                    yield row

        output_counts[PATHLOSS_NAME] = write_jsonl(output_dir / PATHLOSS_NAME, pathloss_rows())

    if uepos_by_ts:
        rows = (
            merge_node_records(uepos_by_ts[key], canonical_ts[key], expected_order=expected_ues)
            for key in aligned_keys
        )
        output_counts[UE_POS_NAME] = write_jsonl(output_dir / UE_POS_NAME, rows)

    if satpos_by_ts:
        rows = (
            merge_node_records(satpos_by_ts[key], canonical_ts[key], expected_order=None)
            for key in aligned_keys
            if key in satpos_by_ts
        )
        output_counts[SAT_POS_NAME] = write_jsonl(output_dir / SAT_POS_NAME, rows)

    # Arquivos desconhecidos continuam com merge simples para não perder logs.
    for logical_name, rows in passthrough_by_name.items():
        if logical_name in {PATHLOSS_NAME, UE_POS_NAME, SAT_POS_NAME}:
            continue
        output_counts[logical_name] = write_jsonl(output_dir / logical_name, rows)

    report["raw_line_counts"] = raw_counts
    report["output_line_counts"] = output_counts
    report["timestamp_precision"] = timestamp_precision
    report["require_sat_positions"] = require_sat_positions
    report["input_files"] = {
        logical_name: [str(path) for path in files]
        for logical_name, files in sorted(files_by_name.items())
    }

    with (output_dir / "alignment_report.json").open("w", encoding="utf-8") as fout:
        json.dump(report, fout, ensure_ascii=False, indent=2)

    return report


def merge_instance_outputs(
    root_dir: str = "resultsns3",
    merged_dir: str = "resultsns3_merged",
    *,
    timestamp_precision: int = 6,
    expected_candidates_per_ue: Optional[int] = None,
    infer_candidates: bool = False,
    keep_raw: bool = True,
    require_sat_positions: bool = True,
) -> Dict[str, Any]:
    root = Path(root_dir)
    out = Path(merged_dir)
    raw_dir = out / "_raw_unaligned" if keep_raw else None

    files_by_name = discover_input_files(root)

    report = align_outputs(
        files_by_name=files_by_name,
        output_dir=out,
        raw_dir=raw_dir,
        timestamp_precision=timestamp_precision,
        expected_candidates_per_ue=expected_candidates_per_ue,
        infer_candidates=infer_candidates,
        require_sat_positions=require_sat_positions,
    )

    print(f"Arquivos alinhados gerados em: {out}")
    if keep_raw:
        print(f"Merge bruto, sem alinhamento, salvo em: {raw_dir}")
    print(f"Relatório: {out / 'alignment_report.json'}")
    print(
        "Resumo: "
        f"UEs={report['expected_ue_count']} | "
        f"timestamps_alinhados={report['aligned_timestamps']} | "
        f"candidatos_esperados={report['expected_candidates_per_ue']}"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge e alinhamento temporal dos logs JSONL do ns-3/CAVIAR."
    )
    parser.add_argument("--root-dir", default="resultsns3")
    parser.add_argument("--merged-dir", default="resultsns3_merged")
    parser.add_argument(
        "--timestamp-precision",
        type=int,
        default=6,
        help="Casas decimais usadas para agrupar timestamps quase iguais.",
    )
    parser.add_argument(
        "--expected-candidates-per-ue",
        type=int,
        default=None,
        help="Ex.: 24. Se informado, remove timestamps onde alguma UE tem menos candidatos.",
    )
    parser.add_argument(
        "--infer-candidates",
        action="store_true",
        help="Infere o número esperado de candidatos pela moda das contagens por UE/timestamp.",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Não salva o merge bruto em _raw_unaligned.",
    )
    parser.add_argument(
        "--no-require-sat-positions",
        action="store_true",
        help="Não exige timestamp correspondente em output_sat_positions.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merge_instance_outputs(
        root_dir=args.root_dir,
        merged_dir=args.merged_dir,
        timestamp_precision=args.timestamp_precision,
        expected_candidates_per_ue=args.expected_candidates_per_ue,
        infer_candidates=args.infer_candidates,
        keep_raw=not args.no_raw,
        require_sat_positions=not args.no_require_sat_positions,
    )
