#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable


def _case_insensitive_get(mapping: dict[str, Any], key: str) -> Any | None:
    key_lower = key.lower()
    for k, v in mapping.items():
        if isinstance(k, str) and k.lower() == key_lower:
            return v
    return None


def _pick_geometry_root(data: Any, geometry_index: int) -> Any:
    if not isinstance(data, dict):
        return data

    geoms = data.get("Geometries")
    if isinstance(geoms, list) and geoms:
        return geoms[geometry_index]
    if isinstance(geoms, dict):
        return geoms
    return data


def _extract_final_energy(geom_root: Any) -> float:
    if not isinstance(geom_root, dict):
        raise KeyError("Expected a JSON object for geometry root")

    sp = geom_root.get("Single_Point_data")
    if sp is None:
        sp = geom_root.get("Single_Point_Data")
    if sp is None:
        sp = _case_insensitive_get(geom_root, "Single_Point_data")

    if not isinstance(sp, dict):
        raise KeyError("Missing Geometries/Single_Point_data (or Single_Point_Data) object")

    energy = sp.get("FinalEnergy")
    if energy is None:
        energy = _case_insensitive_get(sp, "FinalEnergy")
    if energy is None:
        raise KeyError("Missing Geometries/Single_Point_data/FinalEnergy")

    try:
        return float(energy)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"FinalEnergy is not a number: {energy!r}") from exc


def _extract_gradient_tensor(geom_root: Any) -> Any:
    if not isinstance(geom_root, dict):
        raise KeyError("Expected a JSON object for geometry root")

    ng = geom_root.get("Nuclear_Gradient")
    if ng is None:
        ng = _case_insensitive_get(geom_root, "Nuclear_Gradient")
    if ng is None:
        raise KeyError("Missing Geometries/Nuclear_Gradient")

    if isinstance(ng, list):
        if not ng:
            raise KeyError("Geometries/Nuclear_Gradient is an empty list")
        # Some files contain multiple Nuclear_Gradient entries; use the last occurrence.
        ng_entry = None
        for entry in reversed(ng):
            if isinstance(entry, dict) and (_case_insensitive_get(entry, "grad") is not None or "grad" in entry):
                ng_entry = entry
                break
        if ng_entry is None:
            raise KeyError("Geometries/Nuclear_Gradient list has no entry with 'grad'")
    else:
        ng_entry = ng

    if not isinstance(ng_entry, dict):
        raise KeyError("Geometries/Nuclear_Gradient entry is not an object")

    grad = ng_entry.get("grad")
    if grad is None:
        grad = _case_insensitive_get(ng_entry, "grad")
    if grad is None:
        raise KeyError("Missing Geometries/Nuclear_Gradient/grad")
    return grad


def _extract_atomic_charges(geom_root: Any) -> Any:
    if not isinstance(geom_root, dict):
        raise KeyError("Expected a JSON object for geometry root")

    lpa = geom_root.get("Loewdin_Population_Analysis")
    if lpa is None:
        lpa = _case_insensitive_get(geom_root, "Loewdin_Population_Analysis")
    if lpa is None:
        raise KeyError("Missing Geometries/Loewdin_Population_Analysis")

    if isinstance(lpa, list):
        if not lpa:
            raise KeyError("Geometries/Loewdin_Population_Analysis is an empty list")
        # Some files contain multiple Loewdin_Population_Analysis entries; use the last occurrence.
        lpa_entry = None
        for entry in reversed(lpa):
            if isinstance(entry, dict) and (
                _case_insensitive_get(entry, "AtomicCharges") is not None or "AtomicCharges" in entry
            ):
                lpa_entry = entry
                break
        if lpa_entry is None:
            raise KeyError("Geometries/Loewdin_Population_Analysis list has no entry with 'AtomicCharges'")
    else:
        lpa_entry = lpa

    if not isinstance(lpa_entry, dict):
        raise KeyError("Geometries/Loewdin_Population_Analysis entry is not an object")

    charges = lpa_entry.get("AtomicCharges")
    if charges is None:
        charges = _case_insensitive_get(lpa_entry, "AtomicCharges")
    if charges is None:
        raise KeyError("Missing Geometries/Loewdin_Population_Analysis/AtomicCharges")
    return charges


def _extract_final_energy_from_data(data: Any, geometry_index: int | None) -> float:
    if isinstance(data, dict) and isinstance(data.get("Geometries"), list):
        geoms: list[Any] = data["Geometries"]
        if geometry_index is not None:
            return _extract_final_energy(geoms[geometry_index])
        for geom in reversed(geoms):
            try:
                return _extract_final_energy(geom)
            except KeyError:
                continue
        raise KeyError("Could not find Single_Point_data/FinalEnergy in any Geometries[] entry")

    if geometry_index is not None:
        geom_root = _pick_geometry_root(data, geometry_index)
        return _extract_final_energy(geom_root)

    return _extract_final_energy(_pick_geometry_root(data, -1))


def _extract_gradient_tensor_from_data(data: Any, geometry_index: int | None) -> Any:
    if isinstance(data, dict) and isinstance(data.get("Geometries"), list):
        geoms: list[Any] = data["Geometries"]
        if geometry_index is not None:
            return _extract_gradient_tensor(geoms[geometry_index])
        for geom in reversed(geoms):
            try:
                return _extract_gradient_tensor(geom)
            except KeyError:
                continue
        raise KeyError("Could not find Nuclear_Gradient/grad in any Geometries[] entry")

    if geometry_index is not None:
        geom_root = _pick_geometry_root(data, geometry_index)
        return _extract_gradient_tensor(geom_root)

    return _extract_gradient_tensor(_pick_geometry_root(data, -1))


def _extract_atomic_charges_from_data(data: Any, geometry_index: int | None) -> Any:
    if isinstance(data, dict) and isinstance(data.get("Geometries"), list):
        geoms: list[Any] = data["Geometries"]
        if geometry_index is not None:
            return _extract_atomic_charges(geoms[geometry_index])
        for geom in reversed(geoms):
            try:
                return _extract_atomic_charges(geom)
            except KeyError:
                continue
        raise KeyError("Could not find Loewdin_Population_Analysis/AtomicCharges in any Geometries[] entry")

    if geometry_index is not None:
        geom_root = _pick_geometry_root(data, geometry_index)
        return _extract_atomic_charges(geom_root)

    return _extract_atomic_charges(_pick_geometry_root(data, -1))


def _flatten_in_json_order(value: Any) -> Iterable[Any]:
    if isinstance(value, list) or isinstance(value, tuple):
        for item in value:
            yield from _flatten_in_json_order(item)
        return

    if isinstance(value, dict):
        # JSON object key order is preserved by Python's dict.
        for item in value.values():
            yield from _flatten_in_json_order(item)
        return

    yield value


def _write_scalar(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value:.16e}\n", encoding="utf-8")


def _write_column_vector(path: Path, values: Iterable[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v in values:
            f.write(f"{v:.16e}\n")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract FinalEnergy, Nuclear_Gradient/grad, and Loewdin AtomicCharges from mol_* "
            "subdirectories containing input.property.json."
        )
    )
    parser.add_argument(
        "top_level_dir",
        type=Path,
        help="Top-level directory containing mol_* subdirectories.",
    )
    parser.add_argument(
        "--energies-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write per-molecule energy .dat files into. "
            "Default: sibling 'energies' next to the top-level directory."
        ),
    )
    parser.add_argument(
        "--forces-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write per-molecule gradient .dat files into. "
            "Default: sibling 'forces' next to the top-level directory."
        ),
    )
    parser.add_argument(
        "--strucs-dir",
        type=Path,
        default=None,
        help=(
            "Directory to copy per-molecule input.xyz files into. "
            "Default: sibling 'strucs' next to the top-level directory."
        ),
    )
    parser.add_argument(
        "--charges-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write per-molecule Loewdin AtomicCharges .dat files into. "
            "Default: 'charges' inside the top-level directory."
        ),
    )
    parser.add_argument(
        "--geometry-index",
        type=int,
        default=None,
        help=(
            "Which Geometries[] entry to use when the JSON contains a list. "
            "If omitted, the script picks the last entry that contains the requested data."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on the first error instead of skipping problematic subdirectories.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = _parse_args(argv)

    top = args.top_level_dir.expanduser().resolve()
    if not top.is_dir():
        print(f"Error: top-level directory does not exist or is not a directory: {top}", file=sys.stderr)
        return 2

    default_out_base = top.parent
    energies_dir: Path = (args.energies_dir or (default_out_base / "energies")).expanduser().resolve()
    forces_dir: Path = (args.forces_dir or (default_out_base / "forces")).expanduser().resolve()
    strucs_dir: Path = (args.strucs_dir or (default_out_base / "strucs")).expanduser().resolve()
    charges_dir: Path = (args.charges_dir or (top / "charges")).expanduser().resolve()

    mol_dirs = sorted([p for p in top.iterdir() if p.is_dir() and p.name.startswith("mol_")], key=lambda p: p.name)
    if not mol_dirs:
        print(f"No subdirectories starting with 'mol_' found in {top}")
        return 0

    energies_dir.mkdir(parents=True, exist_ok=True)
    forces_dir.mkdir(parents=True, exist_ok=True)
    strucs_dir.mkdir(parents=True, exist_ok=True)
    charges_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    skipped = 0
    for mol_dir in mol_dirs:
        json_path = mol_dir / "input.property.json"
        xyz_path = mol_dir / "struc.xyz"
        mol_name = mol_dir.name[4:] if mol_dir.name.startswith("mol_") else mol_dir.name

        try:
            if not xyz_path.is_file():
                raise FileNotFoundError(f"Missing {xyz_path.name}")

            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            energy = _extract_final_energy_from_data(data, args.geometry_index)
            grad = _extract_gradient_tensor_from_data(data, args.geometry_index)
            charges = _extract_atomic_charges_from_data(data, args.geometry_index)

            grad_values: list[float] = []
            for item in _flatten_in_json_order(grad):
                try:
                    grad_values.append(float(item))
                except (TypeError, ValueError) as exc:
                    raise TypeError(f"Non-numeric gradient entry: {item!r}") from exc

            charge_values: list[float] = []
            for item in _flatten_in_json_order(charges):
                try:
                    charge_values.append(float(item))
                except (TypeError, ValueError) as exc:
                    raise TypeError(f"Non-numeric atomic charge entry: {item!r}") from exc

            _write_scalar(energies_dir / f"{mol_name}.dat", energy)
            _write_column_vector(forces_dir / f"{mol_name}.dat", grad_values)
            _write_column_vector(charges_dir / f"{mol_name}.dat", charge_values)
            shutil.copy2(xyz_path, strucs_dir / f"{mol_name}.xyz")
            ok += 1
        except Exception as exc:
            skipped += 1
            msg = f"Skipping {mol_dir.name}: {exc}"
            if args.strict:
                print(msg, file=sys.stderr)
                raise
            print(msg, file=sys.stderr)
            continue

    print(f"Done. Wrote {ok} molecule(s). Skipped {skipped}.")
    print(f"Energies: {energies_dir}")
    print(f"Forces:   {forces_dir}")
    print(f"Charges:  {charges_dir}")
    print(f"Strucs:   {strucs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
