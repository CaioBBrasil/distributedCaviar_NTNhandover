import json
import random
from pathlib import Path


def parse_tle_file(tle_file_path: str, max_sats: int | None = None, random_select: bool = False) -> dict:
    """
    Lê um arquivo TXT contendo TLEs e retorna um dicionário de satélites.

    Parâmetros
    ----------
    max_sats : int | None
        Número máximo de satélites a retornar.
    random_select : bool
        Se True, seleciona satélites aleatórios.
    """
    with open(tle_file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    all_satellites = []
    i = 0

    while i < len(lines):
        if i + 2 >= len(lines):
            raise ValueError(
                f"Arquivo TLE inválido: entrada incompleta a partir da linha {i + 1}."
            )

        name = lines[i]
        line1 = lines[i + 1]
        line2 = lines[i + 2]

        if not line1.startswith("1 "):
            raise ValueError(f"Linha 1 inválida para o satélite '{name}': {line1}")

        if not line2.startswith("2 "):
            raise ValueError(f"Linha 2 inválida para o satélite '{name}': {line2}")

        all_satellites.append((name, line1, line2))

        i += 3

    # 🔥 Seleção de satélites
    if max_sats is not None:
        if random_select:
            selected = random.sample(all_satellites, min(max_sats, len(all_satellites)))
        else:
            selected = all_satellites[:max_sats]
    else:
        selected = all_satellites

    satellites = {
        name: {
            "line1": line1,
            "line2": line2
        }
        for name, line1, line2 in selected
    }

    return satellites


def build_config(satellites: dict) -> dict:
    return {
        "module": {
            "name": "mobsat",
            "id": "mobility",
            "enabled": True,
            "dependency": {},
            "order": 1,
            "message": {
                "publish": [
                    "mobsat.message.position",
                    "mobsat.message.velocity",
                    "mobsat.message.grafana"
                ],
                "subscribe": []
            }
        },
        "time": {
            "scale_factor_fallback": 5.0
        },
        "satellites": satellites
    }


def convert_tle_txt_to_config(
    tle_file_path: str,
    output_json_path: str,
    max_sats: int | None = None,
    random_select: bool = False
) -> None:
    satellites = parse_tle_file(
        tle_file_path,
        max_sats=max_sats,
        random_select=random_select
    )

    config = build_config(satellites)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Arquivo gerado com sucesso: {output_json_path}")
    print(f"Total de satélites: {len(satellites)}")


if __name__ == "__main__":
    input_tle_file = "aux_scripts/starlinltle.txt"
    output_config_file = "aux_scripts/mobsat_config.json"

    # 🔧 Controle aqui
    MAX_SATS = None        # None = todos
    RANDOM_SELECT = False # True = seleção aleatória

    convert_tle_txt_to_config(
        input_tle_file,
        output_config_file,
        max_sats=MAX_SATS,
        random_select=RANDOM_SELECT
    )