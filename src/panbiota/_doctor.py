"""Environment diagnostic report (`panbiota doctor`) across all 16 PANBIOTA tools + Orrery."""
from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import shutil
import sys
from typing import Any, Dict, List

from ._registry import TOOLS, ToolSpec, get_installed_version


def _probe_cuda() -> str:
    """Detect PyTorch CUDA/MPS availability safely without failing when torch is absent."""
    if importlib.util.find_spec("torch") is None:
        return "CPU (no torch)"
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"CUDA ({name})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "MPS"
        return "CPU"
    except Exception:
        return "CPU"


def _probe_tool_accel(spec: ToolSpec, cuda_status: str) -> str:
    """Inspect bundled native artifacts and available compute backend for an installed tool."""
    pkg_spec = importlib.util.find_spec(spec.import_name)
    if pkg_spec is None:
        return "-"
    has_native = False
    if pkg_spec.submodule_search_locations:
        from pathlib import Path

        for loc in pkg_spec.submodule_search_locations:
            p = Path(loc)
            if any(p.rglob("*.so")) or any(p.rglob("*.dylib")) or any(p.rglob("*.pyd")):
                has_native = True
                break
            if (p / "bin").is_dir() or (p / "_bin").is_dir():
                has_native = True
                break

    gpu_capable = spec.key in {
        "pp", "embed", "cluster", "traj", "da", "de", "grn", "spatial",
        "atac", "search", "map", "align", "call_variants", "annotate",
    }
    tags: List[str] = []
    if has_native:
        tags.append("Native")
    if gpu_capable and cuda_status.startswith("CUDA"):
        tags.append("CUDA")
    elif gpu_capable and cuda_status == "MPS":
        tags.append("MPS")
    jit_compilers = {
        "assemble_genome": ("g++", "clang++"),
        "map": ("g++",),
        "align": ("g++", "clang++", "c++"),
    }
    if spec.key in jit_compilers and not has_native:
        cxx = os.environ.get("CXX")
        has_compiler = bool(
            (cxx and shutil.which(cxx))
            or any(shutil.which(c) for c in jit_compilers[spec.key])
        )
        if not has_compiler:
            return "needs C++ compiler"
    if not tags:
        tags.append("CPU")
    return "+".join(tags)


def collect_doctor_report(*, check_accel: bool = True) -> Dict[str, Any]:
    """Collect structured status metadata for PANBIOTA and all 16+1 registered packages."""
    from . import __version__

    cuda_status = _probe_cuda() if check_accel else "skipped"
    rows: List[Dict[str, Any]] = []
    installed_core = 0
    total_core = 0

    for spec in TOOLS:
        ver = get_installed_version(spec.dist_name)
        installed = ver is not None
        if spec.core:
            total_core += 1
            if installed:
                installed_core += 1
        accel = _probe_tool_accel(spec, cuda_status) if (installed and check_accel) else ("-" if not installed else "skipped")
        hint = "" if installed else f"pip install {spec.dist_name}"
        rows.append(
            {
                "tool": spec.name,
                "key": spec.key,
                "package": spec.dist_name,
                "category": spec.category,
                "core": spec.core,
                "installed": installed,
                "version": ver or "missing",
                "min_version": spec.min_version,
                "accel": accel,
                "entrypoints": list(spec.entrypoints),
                "install_hint": hint,
                "extra": spec.extra,
            }
        )

    return {
        "panbiota_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": cuda_status,
        "installed_core": installed_core,
        "total_core": total_core,
        "tools": rows,
    }


def format_doctor_table(report: Dict[str, Any]) -> str:
    """Format a clean, readable plain-text table for terminal output."""
    lines = [
        f"PANBIOTA v{report['panbiota_version']}  |  Python {report['python']}  |  Compute: {report['gpu']}",
        f"Core methods installed: {report['installed_core']}/{report['total_core']}",
        "",
    ]
    headers = ("Tool", "API", "Package", "Version", "Backend", "Install Hint")
    body_rows = []
    for r in report["tools"]:
        label = r["tool"] if r["core"] else f"{r['tool']} (opt)"
        api = r["entrypoints"][0] if r["entrypoints"] else "(standalone)"
        ver = r["version"] if r["installed"] else "not installed"
        body_rows.append((label, api, r["package"], ver, r["accel"], r["install_hint"]))

    widths = [max(len(headers[i]), *(len(row[i]) for row in body_rows)) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines.append(fmt.format(*headers))
    lines.append("  ".join("-" * w for w in widths))
    for row in body_rows:
        lines.append(fmt.format(*row))

    missing = [r for r in report["tools"] if not r["installed"]]
    if missing:
        lines.append("")
        lines.append('Tip: install core methods with `pip install "panbiota[all]"` (and `[spatial-seg]` / `[wave3]` for Wave-3 tools)')
    return "\n".join(lines)


def doctor(*, print_report: bool = True, check_accel: bool = True) -> Dict[str, Any]:
    """Inspect installed PANBIOTA backends, versions, compute backend, and missing install hints."""
    report = collect_doctor_report(check_accel=check_accel)
    if print_report:
        print(format_doctor_table(report), file=sys.stdout)
    return report
