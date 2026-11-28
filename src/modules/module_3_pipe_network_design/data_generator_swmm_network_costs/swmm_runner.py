"""
swmm_runner.py

Run SWMM models, detect surcharged conduits, increase diameters, and rerun
until the network stabilizes or a maximum number of iterations is reached.

This version is designed for very large batches:
- each model is processed in a fresh subprocess
- avoids accumulation of leaked file handles inside SWMM/pyswmm
- uses short temporary .rpt/.out paths
- logs failures and not-fully-stable models
- does not stop the full batch when one model fails
- keeps the final iteration model even if surcharge remains after max_iterations
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from pyswmm import Simulation

import hashlib


COMMERCIAL_DIAMETERS_M = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4]
MAX_RESIZE_ITERATIONS = 20

TEMP_SWMM_DIR = Path(tempfile.gettempdir()) / "swmm_batch"
TEMP_SWMM_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = Path("models_not_fully_stable.txt")


class SwmmRunnerError(RuntimeError):
    """Raised when a SWMM model cannot be stabilized."""


def append_to_log(message: str, log_file: Path = LOG_FILE) -> None:
    """Append a message to the batch log file."""
    try:
        with log_file.open("a", encoding="utf-8") as f:
            f.write(message + "\n")
    except OSError:
        # If the parent process somehow has file-handle pressure,
        # still print the message so it isn't lost.
        print(message)


def increase_diameter(current_diameter_m: float) -> float:
    """Increase to the next available commercial diameter."""
    for diameter in COMMERCIAL_DIAMETERS_M:
        if current_diameter_m < diameter:
            return diameter
    return COMMERCIAL_DIAMETERS_M[-1]


def _temp_report_path(inp_path: Path) -> Path:
    return TEMP_SWMM_DIR / f"{inp_path.stem}.rpt"


def _temp_output_path(inp_path: Path) -> Path:
    return TEMP_SWMM_DIR / f"{inp_path.stem}.out"


def cleanup_temp_files(inp_path: Path) -> None:
    """Delete temporary SWMM report/output files for a model if present."""
    for p in (_temp_report_path(inp_path), _temp_output_path(inp_path)):
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass


def run_model(inp_path: Path) -> Path:
    """
    Run one SWMM model and return the temporary report path.
    """
    rpt_path = _temp_report_path(inp_path)
    out_path = _temp_output_path(inp_path)

    cleanup_temp_files(inp_path)

    try:
        with Simulation(str(inp_path), str(rpt_path), str(out_path)) as sim:
            sim.execute()
    except Exception:
        print(f"\nSWMM failed for model:\n{inp_path}\n")
        raise
    finally:
        gc.collect()

    return rpt_path


def find_surcharged_conduits(report_path: Path) -> list[str]:
    """
    Parse the SWMM report and return surcharged conduit IDs.
    """
    if not report_path.exists():
        raise SwmmRunnerError(f"Report file not found: {report_path}")

    lines = report_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    if any("No conduits were surcharged." in line for line in lines):
        return []

    header_idx = None
    for i, line in enumerate(lines):
        if "Conduit                Both Ends  Upstream  Dnstream   Normal Flow   Limited" in line:
            header_idx = i
            break

    if header_idx is None:
        return []

    surcharged: list[str] = []
    for line in lines[header_idx + 2:]:
        if not line.strip():
            break
        parts = line.split()
        if parts:
            surcharged.append(parts[0])

    return surcharged


def update_xsections_diameters(inp_path: Path, output_path: Path, conduit_ids: Iterable[str]) -> None:
    """Write a new .inp file with increased diameters for selected conduits."""
    conduit_ids = set(conduit_ids)
    if not conduit_ids:
        output_path.write_text(inp_path.read_text(encoding="utf-8"), encoding="utf-8")
        return

    in_xsections = False
    updated_lines: list[str] = []

    for line in inp_path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True):
        stripped = line.strip()

        if stripped.startswith("[XSECTIONS]"):
            in_xsections = True
            updated_lines.append(line)
            continue

        if in_xsections and stripped.startswith("[") and not stripped.startswith("[XSECTIONS]"):
            in_xsections = False

        if in_xsections and stripped and not stripped.startswith(";;"):
            parts = line.split()
            if len(parts) >= 3 and parts[0] in conduit_ids:
                link_id = parts[0]
                shape = parts[1]
                current_diameter = float(parts[2])
                new_diameter = increase_diameter(current_diameter)
                rest = parts[3:]
                rebuilt = [link_id, shape, f"{new_diameter:.3f}", *rest]
                updated_lines.append("\t".join(map(str, rebuilt)) + "\n")
                continue

        updated_lines.append(line)

    output_path.write_text("".join(updated_lines), encoding="utf-8")


def simulate_model_until_stable(
    inp_path: Path,
    max_iterations: int = MAX_RESIZE_ITERATIONS,
    keep_intermediate: bool = False,
    log_file: Path = LOG_FILE,
) -> Path:
    """
    Run a SWMM model, resize surcharged conduits, and rerun until stable.

    If the model is still surcharged after max_iterations, the last resized model
    is kept and logged, but no exception is raised.
    """
    if not inp_path.exists():
        append_to_log(f"Missing input model: {inp_path}", log_file)
        return inp_path

    current_inp = inp_path
    working_inp = inp_path.with_name(f"{inp_path.stem}_working.inp")
    final_inp = inp_path.with_name(f"{inp_path.stem}_stabilized.inp")

    for iteration in range(max_iterations + 1):
        try:
            rpt_path = run_model(current_inp)
            surcharged = find_surcharged_conduits(rpt_path)
        except Exception as e:
            append_to_log(f"SWMM failed to run: {inp_path} | Error: {e}", log_file)
            cleanup_temp_files(current_inp)
            return current_inp
        finally:
            cleanup_temp_files(current_inp)
            gc.collect()

        if not surcharged:
            if current_inp != final_inp and current_inp.exists():
                shutil.copy2(current_inp, final_inp)
            else:
                final_inp = current_inp

            if not keep_intermediate and working_inp.exists():
                try:
                    working_inp.unlink()
                except Exception:
                    pass

            print(f"Stable model reached: {final_inp.name}")
            return final_inp

        if iteration == max_iterations:
            final_inp = inp_path.with_name(f"{inp_path.stem}_maxiter.inp")
            if current_inp.exists():
                shutil.copy2(current_inp, final_inp)

            append_to_log(
                f"Not fully stable after {max_iterations} iterations: {inp_path} | "
                f"Saved final model: {final_inp} | Remaining surcharged conduits: {len(surcharged)}",
                log_file,
            )

            print(
                f"Reached max iterations for {inp_path.name}. "
                f"Using last resized model: {final_inp.name}"
            )
            return final_inp

        if keep_intermediate:
            next_inp = inp_path.with_name(f"{inp_path.stem}_resize_{iteration + 1}.inp")
        else:
            next_inp = working_inp

        update_xsections_diameters(current_inp, next_inp, surcharged)
        print(
            f"Iteration {iteration + 1}: resized {len(surcharged)} conduits "
            f"in {current_inp.name} -> {next_inp.name}"
        )
        current_inp = next_inp

    return current_inp


def _run_single_model_subprocess(
    inp_path: Path,
    max_iterations: int,
) -> tuple[bool, str]:
    """
    Run one model in a fresh Python subprocess.

    Returns
    -------
    (success, combined_output)
    """
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-model",
        str(inp_path),
        "--max-iterations",
        str(max_iterations),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    combined_output = (result.stdout or "") + (result.stderr or "")
    return result.returncode == 0, combined_output


def simulate_models(
    inp_paths: Iterable[Path],
    max_iterations: int = MAX_RESIZE_ITERATIONS,
    log_file: Path = LOG_FILE,
) -> list[Path]:
    """
    Simulate and stabilize multiple SWMM models.

    Each model is run in a fresh subprocess to prevent SWMM/pyswmm file-handle
    leakage from accumulating across large batches.
    """
    final_models: list[Path] = []

    for inp_path in inp_paths:
        inp_path = Path(inp_path)
        success, output = _run_single_model_subprocess(inp_path, max_iterations)

        if output.strip():
            print(output.strip())

        if not success:
            append_to_log(f"Subprocess failed: {inp_path}", log_file)

        stabilized = inp_path.with_name(f"{inp_path.stem}_stabilized.inp")
        maxiter = inp_path.with_name(f"{inp_path.stem}_maxiter.inp")

        if stabilized.exists():
            final_models.append(stabilized)
        elif maxiter.exists():
            final_models.append(maxiter)
        else:
            # fall back to original if nothing else exists
            final_models.append(inp_path)

    return final_models


def simulate_all_models_in_folder(
    folder: Path,
    max_iterations: int = MAX_RESIZE_ITERATIONS,
    log_file: Path = LOG_FILE,
) -> list[Path]:
    """Find all .inp files below a folder and stabilize them."""
    inp_paths = sorted(
        p for p in folder.rglob("*.inp")
        if "_working" not in p.stem
        and "_resize_" not in p.stem
        and "_stabilized" not in p.stem
        and "_maxiter" not in p.stem
    )
    return simulate_models(inp_paths, max_iterations=max_iterations, log_file=log_file)


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_original_inp(outlet_folder: Path) -> Path | None:
    """
    Return the original model .inp in an outlet folder.

    Excludes generated variants like:
    - *_working.inp
    - *_resize_*.inp
    - *_stabilized.inp
    - *_maxiter.inp
    """
    candidates = []
    for p in outlet_folder.glob("*.inp"):
        stem = p.stem
        if (
            "_working" in stem
            or "_resize_" in stem
            or stem.endswith("_stabilized")
            or stem.endswith("_maxiter")
        ):
            continue
        candidates.append(p)

    return sorted(candidates)[0] if candidates else None


def find_final_model(outlet_folder: Path) -> Path | None:
    """Return *_stabilized.inp or *_maxiter.inp if present."""
    stabilized = sorted(outlet_folder.glob("*_stabilized.inp"))
    if stabilized:
        return stabilized[0]

    maxiter = sorted(outlet_folder.glob("*_maxiter.inp"))
    if maxiter:
        return maxiter[0]

    return None


def copy_final_model_to_folder(source_final_model: Path, target_original_inp: Path) -> Path:
    """
    Copy a previously computed final model into a new outlet folder, renaming it
    consistently with the target original model stem.
    """
    target_folder = target_original_inp.parent

    if source_final_model.stem.endswith("_stabilized"):
        suffix = "_stabilized.inp"
    elif source_final_model.stem.endswith("_maxiter"):
        suffix = "_maxiter.inp"
    else:
        suffix = "_copied.inp"

    target_final = target_folder / f"{target_original_inp.stem}{suffix}"
    shutil.copy2(source_final_model, target_final)
    return target_final


def build_completed_model_cache(output_root: Path) -> dict[str, Path]:
    """
    Build a cache:
        fingerprint(original_inp) -> final_model_path

    using already completed folders.
    """
    cache: dict[str, Path] = {}

    for outlet_folder in sorted(output_root.rglob("outlet_*")):
        if not outlet_folder.is_dir():
            continue

        original_inp = find_original_inp(outlet_folder)
        final_model = find_final_model(outlet_folder)

        if original_inp is None or final_model is None:
            continue

        try:
            fp = file_sha256(original_inp)
            cache[fp] = final_model
        except Exception as e:
            append_to_log(f"Could not fingerprint completed model {original_inp} | Error: {e}")

    return cache


def filter_models_from_combination(inp_paths: list[Path], start_from_combination: str | None) -> list[Path]:
    """
    Keep only models whose path is inside or after the requested combination folder.
    """
    if start_from_combination is None:
        return inp_paths

    filtered = []
    for p in inp_paths:
        combo_name = None
        for part in p.parts:
            if part.startswith("combination_"):
                combo_name = part
                break

        if combo_name is None:
            continue

        if combo_name >= start_from_combination:
            filtered.append(p)

    return filtered


def simulate_models_with_cache(
    inp_paths: list[Path],
    output_root: Path,
    max_iterations: int = MAX_RESIZE_ITERATIONS,
    log_file: Path = LOG_FILE,
    start_from_combination: str | None = None,
) -> list[Path]:
    """
    Simulate models with deduplication by original INP fingerprint.

    If an identical network was already completed earlier, copy its final result
    instead of rerunning SWMM.
    """
    final_models: list[Path] = []

    inp_paths = filter_models_from_combination(inp_paths, start_from_combination)
    cache = build_completed_model_cache(output_root)

    print(f"Initial completed-model cache size: {len(cache)}")

    for inp_path in inp_paths:
        inp_path = Path(inp_path)

        # Skip if this folder is already finished
        existing_final = find_final_model(inp_path.parent)
        if existing_final is not None:
            final_models.append(existing_final)
            continue

        try:
            fp = file_sha256(inp_path)
        except Exception as e:
            append_to_log(f"Could not fingerprint pending model {inp_path} | Error: {e}", log_file)
            continue

        # Reuse previous result if identical network already solved
        if fp in cache:
            try:
                copied_final = copy_final_model_to_folder(cache[fp], inp_path)
                final_models.append(copied_final)
                print(f"Copied cached result for {inp_path}")
                continue
            except Exception as e:
                append_to_log(f"Failed to copy cached result to {inp_path} | Error: {e}", log_file)

        # Otherwise run it
        try:
            final_model = simulate_model_until_stable(
                inp_path=inp_path,
                max_iterations=max_iterations,
                keep_intermediate=False,
                log_file=log_file,
            )
            final_models.append(final_model)

            # Add newly solved model to cache
            try:
                cache[fp] = final_model
            except Exception:
                pass

        except Exception as e:
            append_to_log(f"Unexpected batch error: {inp_path} | Error: {e}", log_file)
            print(f"Skipping failing model: {inp_path}")
            continue

    return final_models


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--single-model", type=str, default=None)
    parser.add_argument("--max-iterations", type=int, default=MAX_RESIZE_ITERATIONS)
    args = parser.parse_args()

    if args.single_model is not None:
        final_path = simulate_model_until_stable(
            inp_path=Path(args.single_model),
            max_iterations=args.max_iterations,
            keep_intermediate=False,
            log_file=LOG_FILE,
        )
        print(final_path)
    else:
        MODEL_ROOT = Path("module_3_generated_data/output/subnetworks")
        stabilized = simulate_all_models_in_folder(MODEL_ROOT, max_iterations=args.max_iterations)
        print(f"Processed {len(stabilized)} models.")