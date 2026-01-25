#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_sd_analysis.py (fixed version)

Fixes applied (based on your pasted code and observed failure modes):
- CRITICAL: Fix indentation so per-mouse processing is inside the per-rec loop.
- Ensure groups_to_compare is always defined before use.
- Separate-mode pairing:
    - If groups_to_compare is provided, pair BL/SD by extracting a known group name
      from rec_dir.name (token match, then substring match).
    - If multiple rec_dirs exist for the same group, pair them in appearance order.
    - If no groups_to_compare, fall back to exact name matching.
- Group-wise storage for summary:
    - Produce group summary pages separately: GroupA (BL vs SD), GroupB (BL vs SD).
- Keep your layout changes:
    - Per-mouse page: left NREM/Delta time series, right NREM/Delta BL-vs-SD bars (split into two panels).
    - LD (gold/black) bar drawn just above x-axis; y-limits bottom=0 for time series.
    - x ticks: 0,6,12,18,24.
- Remove top/right spines globally per axis (keep x/y axes).

Notes:
- Delta Density definition remains the same as your current code:
    delta_density(epoch) = mean( percentage_psd(epoch, freq<4Hz) )
  (If you want "sum" instead, change np.nanmean -> np.nansum in load_and_process_mouse.)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy import stats

# --- Imports ---
try:
    import stage
    import faster2lib.eeg_tools as et
    import faster2lib.summary_psd as sp
except ImportError as e:
    print(f"[ERROR] Required libraries not found: {e}")
    print("Please ensure 'stage.py' and 'faster2lib' are in the python path.")
    sys.exit(1)

# --- Constants ---
DELTA_FREQ_UP_LIMIT = 4.0  # Hz (<4.0 Hz)
DELTA_FREQ_DOWN_LIMIT = 0.5
XTICKS_0_24 = [0, 6, 12, 18, 24]


# -----------------------------
# style helpers
# -----------------------------
def despine_keep_xy(ax: plt.Axes) -> None:
    """Hide top/right spines; keep x/y axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# -----------------------------
# config / metadata
# -----------------------------
def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_metadata(data_dir: Path) -> Tuple[datetime, int, pd.DataFrame]:
    """Read exp.info.csv and mouse.info.csv (lightly robust)."""
    exp_path = data_dir / "exp.info.csv"
    mouse_path = data_dir / "mouse.info.csv"
    if not exp_path.exists():
        raise FileNotFoundError(f"exp.info.csv not found: {exp_path}")
    if not mouse_path.exists():
        raise FileNotFoundError(f"mouse.info.csv not found: {mouse_path}")

    # exp.info.csv: tolerate header/no-header
    try:
        exp_df = pd.read_csv(exp_path, skiprows=1, header=None, engine="python")
    except Exception:
        exp_df = pd.read_csv(exp_path, header=None, engine="python")
        if "Experiment label" in str(exp_df.iloc[0, 0]):
            exp_df = pd.read_csv(exp_path, skiprows=1, header=None, engine="python")

    s_dt_str = str(exp_df.iloc[0, 2])
    try:
        start_dt = pd.to_datetime(s_dt_str).to_pydatetime()
    except Exception:
        start_dt = pd.to_datetime(s_dt_str, format="%Y/%m/%d %H:%M:%S").to_pydatetime()

    sample_freq = int(float(exp_df.iloc[0, 4]))

    mouse_df = pd.read_csv(mouse_path, skiprows=1, header=None, engine="python", dtype=str)
    mouse_df.columns = ["Device label", "Mouse group", "Mouse ID", "DOB", "Stats report", "Note"]
    for col in ["Device label", "Mouse group", "Mouse ID", "Stats report"]:
        mouse_df[col] = mouse_df[col].astype(str).str.strip()

    return start_dt, sample_freq, mouse_df


def infer_stage_ext(result_dir: Path, device_label: str) -> str:
    if (result_dir / f"{device_label}.faster2.stage.csv").exists():
        return "faster2"
    if (result_dir / f"{device_label}.stage.csv").exists():
        return ""
    for ext in ["faster2", "", ".faster2"]:
        try:
            et.read_stages(str(result_dir), device_label, ext)
            return ext
        except Exception:
            continue
    return ""


def list_rec_dirs_from_data_dir_list(data_dir_list: List[str]) -> List[Path]:
    """Validate rec_dirs specified in config: require rec_dir/data/mouse.info.csv."""
    rec_dirs: List[Path] = []
    for p in data_dir_list:
        rec_dir = Path(p)
        if not rec_dir.exists() or not rec_dir.is_dir():
            print(f"[WARN] rec_dir does not exist: {rec_dir}")
            continue
        if not (rec_dir / "data" / "mouse.info.csv").exists():
            print(f"[WARN] mouse.info.csv not found under: {rec_dir}/data")
            continue
        rec_dirs.append(rec_dir)
    return rec_dirs


# -----------------------------
# separate pairing helpers
# -----------------------------
def extract_group_from_rec_name(rec_name: str, groups_to_compare: List[str]) -> Optional[str]:
    """
    Extract a known group name from rec_dir.name.
      1) exact token match by '_' split (case-insensitive)
      2) substring match in whole name (case-insensitive)
    Returns the original label from groups_to_compare.
    """
    name = str(rec_name).strip()
    tokens = [t.strip() for t in name.split("_") if t.strip()]
    tokens_low = [t.lower() for t in tokens]
    name_low = name.lower()

    group_map = {str(g).strip().lower(): str(g).strip() for g in groups_to_compare if str(g).strip()}
    groups_low = sorted(group_map.keys(), key=len, reverse=True)

    for g in groups_low:
        if g in tokens_low:
            return group_map[g]
    for g in groups_low:
        if g and (g in name_low):
            return group_map[g]
    return None


def build_rec_dir_map_by_group(rec_dirs: List[Path], groups_to_compare: List[str], label: str) -> Dict[str, List[Path]]:
    """Map group -> list[rec_dir] (stable order)."""
    m: Dict[str, List[Path]] = {}
    for p in rec_dirs:
        g = extract_group_from_rec_name(p.name, groups_to_compare)
        if g is None:
            print(f"[WARN] Could not extract group from {label} rec_dir.name='{p.name}' using groups_to_compare={groups_to_compare}")
            continue
        m.setdefault(g, []).append(p)
    return m


# -----------------------------
# signal processing core
# -----------------------------
def load_and_process_mouse(
    rec_dir: Path,
    device: str,
    epoch_len: int,
    result_dir_name: str
) -> Optional[Dict[str, Any]]:
    """Compute raw PSD using summary_psd and derive delta density per epoch."""
    data_dir = rec_dir / "data"
    result_dir = rec_dir / result_dir_name

    # fallback: csv directly under rec_dir
    if not (data_dir / "exp.info.csv").exists():
        if (rec_dir / "exp.info.csv").exists() and (rec_dir / "mouse.info.csv").exists():
            data_dir = rec_dir
        else:
            print(f"[WARN] No valid data dir found for {rec_dir}")
            return None

    try:
        start_dt, fs, mouse_df_all = read_metadata(data_dir)
    except Exception as e:
        print(f"[WARN] read_metadata failed for {rec_dir}: {e}")
        return None

    target_row = mouse_df_all[mouse_df_all["Device label"].astype(str).str.strip() == device.strip()]
    if target_row.empty:
        return None

    mouse_info = target_row.copy()
    mouse_info["Experiment label"] = rec_dir.name
    mouse_info["FASTER_DIR"] = str(rec_dir)

    stage_ext = infer_stage_ext(result_dir, device)
    if stage_ext == "" and not (result_dir / f"{device}.stage.csv").exists():
        print(f"[WARN] Stage file missing for {device} under {result_dir}")
        return None

    try:
        psd_info_list = sp.make_target_psd_info(
            mouse_info,
            slice(None),
            epoch_len,
            fs,
            stage_ext,
            start_dt,
            result_dir_name
        )
    except Exception as e:
        print(f"[ERROR] sp.make_target_psd_info failed for {device} in {rec_dir.name}: {e}")
        return None

    if not psd_info_list:
        return None

    info = psd_info_list[0]
    raw_psd = info.get("raw")
    stages = info.get("stage_call")
    if raw_psd is None or stages is None:
        return None

    stages = np.array([str(s).upper().strip() for s in stages], dtype=object)

    # Percentage PSD (row-wise)
    row_sum = np.nansum(raw_psd, axis=1)
    valid = row_sum > 0
    perc_psd = np.full_like(raw_psd, np.nan, dtype=float)
    perc_psd[valid] = 100.0 * (raw_psd[valid].T / row_sum[valid]).T

    freq_bins = sp.psd_freq_bins(fs)
    bidx_delta = np.where((freq_bins > DELTA_FREQ_DOWN_LIMIT) & (freq_bins < DELTA_FREQ_UP_LIMIT))[0]

    # NOTE: mean across delta bins (your current behavior)
    delta_density = np.nanmean(perc_psd[:, bidx_delta], axis=1)

    return {
        "start_dt": start_dt,
        "stages": stages,
        "delta": delta_density,
        "fs": fs,
    }

def align_and_bin(
    data_dict: Dict[str, Any],
    target_start_dt: datetime,
    epoch_len: int,
    ld_start_h: int,
    max_hours: int = 24
) -> pd.DataFrame:
    """
    (UPDATED) Slice from target_start_dt, but only within the available recording range.
    - Previously: returned empty unless full 24h existed.
    - Now: returns as many full hours as available (up to max_hours).

    Returns:
      DataFrame with length = n_hours_available (<= max_hours)
      columns: ZT_bin (0..n_hours-1), ZT, Wake, NREM, REM, Delta

    Notes:
    - Wake/NREM/REM are min/hour.
    - Delta is mean(delta_density) within NREM epochs of that hour.
    """

    exp_start = data_dict["start_dt"]
    stages = data_dict["stages"]
    delta = data_dict["delta"]

    n_epochs_total = min(len(stages), len(delta))
    if n_epochs_total <= 0:
        return pd.DataFrame()

    epochs_per_hr = int(3600 / epoch_len)
    if epochs_per_hr <= 0:
        raise ValueError("epoch_len is too large; epochs_per_hr <= 0")

    # offset epoch from experiment start
    offset_sec = (target_start_dt - exp_start).total_seconds()
    start_idx = int(offset_sec // epoch_len)

    # clamp to available range
    if start_idx >= n_epochs_total:
        return pd.DataFrame()  # target start is after recording end
    if start_idx < 0:
        start_idx = 0  # clamp to recording start

    # Determine how many full hours are available from start_idx
    remaining_epochs = n_epochs_total - start_idx
    max_full_hours_by_data = remaining_epochs // epochs_per_hr
    n_hours = min(max_hours, max_full_hours_by_data)

    if n_hours <= 0:
        return pd.DataFrame()

    end_idx = start_idx + n_hours * epochs_per_hr

    sub_st = np.asarray(stages[:n_epochs_total], dtype=object)[start_idx:end_idx]
    sub_delta = np.asarray(delta[:n_epochs_total], dtype=float)[start_idx:end_idx]

    # ZT of target start
    start_zt_abs = (target_start_dt.hour + target_start_dt.minute / 60.0) - ld_start_h
    if start_zt_abs < 0:
        start_zt_abs += 24

    rows = []
    for h in range(n_hours):
        p_start = h * epochs_per_hr
        p_end = (h + 1) * epochs_per_hr

        st_bin = sub_st[p_start:p_end]
        delta_bin = sub_delta[p_start:p_end]

        current_zt = (start_zt_abs + h) % 24

        w = np.sum(st_bin == "WAKE") * epoch_len / 60.0
        n = np.sum(st_bin == "NREM") * epoch_len / 60.0
        r = np.sum(st_bin == "REM") * epoch_len / 60.0

        d_val = np.nan
        is_nrem = (st_bin == "NREM")
        if np.any(is_nrem):
            d_val = np.nanmean(delta_bin[is_nrem])

        rows.append({
            "ZT_bin": h,     # now 0..n_hours-1 (not fixed 0..23)
            "ZT": current_zt,
            "Wake": w,
            "NREM": n,
            "REM": r,
            "Delta": d_val
        })

    return pd.DataFrame(rows)


# -----------------------------
# SD period helpers + plots
# -----------------------------
def _hours_between(a: datetime, b: datetime) -> int:
    """Return integer hours between datetimes (floor)."""
    return int((b - a).total_seconds() // 3600)


def _start_zt_abs(dt: datetime, ld_start_h: int) -> float:
    """Compute ZT at dt, with ZT0 defined at ld_start_h:00."""
    zt = (dt.hour + dt.minute / 60.0) - float(ld_start_h)
    if zt < 0:
        zt += 24.0
    return zt


def align_and_bin_sd_with_padding(
    data_dict: Dict[str, Any],
    desired_sd_start_dt: datetime,
    desired_sd_end_dt: datetime,
    actual_sd_start_dt: datetime,
    epoch_len: int,
    ld_start_h: int,
) -> pd.DataFrame:
    """
    Create SD time series aligned to the *desired* SD window.
    If actual_sd_start_dt is later than desired_sd_start_dt, pad missing leading hours with zeros.

    Output:
      DataFrame with ZT_bin starting at 0 (relative to desired_sd_start_dt),
      length = desired_duration_hours (at least 1),
      columns: ZT_bin, ZT, Wake, NREM, REM, Delta

    Padding:
      - Missing leading hours: Wake/NREM/REM/Delta = 0
      - Remaining hours are filled from actual data (as many as available).
    """
    # desired duration in hours (at least 1)
    desired_hours = max(1, _hours_between(desired_sd_start_dt, desired_sd_end_dt))
    # Use the later of (desired start, actual start) for data extraction to keep alignment correct.
    actual_extract_start_dt = max(actual_sd_start_dt, desired_sd_start_dt)

    pad_hours = max(0, _hours_between(desired_sd_start_dt, actual_extract_start_dt))

    remaining_hours = max(0, desired_hours - pad_hours)
    df_actual = pd.DataFrame()
    if remaining_hours > 0:
        df_actual = align_and_bin(
            data_dict=data_dict,
            target_start_dt=actual_extract_start_dt,
            epoch_len=epoch_len,
            ld_start_h=ld_start_h,
            max_hours=remaining_hours,
        )


    # build desired template (0..desired_hours-1)
    zt0 = _start_zt_abs(desired_sd_start_dt, ld_start_h)

    rows = []
    for h in range(desired_hours):
        rows.append({
            "ZT_bin": h,
            "ZT": (zt0 + h) % 24.0,
            "Wake": 0.0,
            "NREM": 0.0,
            "REM": 0.0,
            "Delta": 0.0,
        })
    df = pd.DataFrame(rows)

    # inject actual data after padding
    if not df_actual.empty:
        # df_actual has ZT_bin starting at 0 for actual start; place it at desired bin = pad_hours + h
        for _, r in df_actual.iterrows():
            h_dst = int(pad_hours + int(r["ZT_bin"]))
            if 0 <= h_dst < desired_hours:
                df.loc[df["ZT_bin"] == h_dst, ["Wake", "NREM", "REM", "Delta"]] = [
                    float(r["Wake"]),
                    float(r["NREM"]),
                    float(r["REM"]),
                    float(r["Delta"]),
                ]

    return df


def sd_duration_hours(sd_start_zt: float, sd_end_zt: float) -> int:
    if sd_start_zt < sd_end_zt:
        return int(round(sd_end_zt - sd_start_zt))
    return int(round((24.0 - sd_start_zt) + sd_end_zt))


def is_in_sd_window(zt_vals: np.ndarray, sd_start_zt: float, sd_end_zt: float) -> np.ndarray:
    z = np.asarray(zt_vals, dtype=float) % 24.0
    if sd_start_zt < sd_end_zt:
        return (sd_start_zt <= z) & (z < sd_end_zt)
    else:
        return (sd_start_zt <= z) | (z < sd_end_zt)


def extract_sd_period_bins(df_24h: pd.DataFrame, sd_start_zt: float, sd_end_zt: float) -> pd.DataFrame:
    if df_24h is None or df_24h.empty:
        return pd.DataFrame()

    req_cols = {"ZT_bin", "ZT", "Wake", "NREM", "REM"}
    if not req_cols.issubset(set(df_24h.columns)):
        return pd.DataFrame()

    zt_vals = df_24h["ZT"].to_numpy(dtype=float)
    mask = is_in_sd_window(zt_vals, sd_start_zt, sd_end_zt)
    if not np.any(mask):
        return pd.DataFrame()

    out = df_24h.loc[mask].copy().sort_values("ZT_bin").reset_index(drop=True)
    out["t_rel"] = out["ZT_bin"].to_numpy(dtype=float) - float(out.loc[0, "ZT_bin"])
    return out


def compute_sd_efficiency_wake_percent(df_sd: pd.DataFrame) -> float:
    if df_sd is None or df_sd.empty:
        return np.nan
    wake_min = float(np.nansum(df_sd["Wake"].to_numpy(dtype=float)))
    nrem_min = float(np.nansum(df_sd["NREM"].to_numpy(dtype=float)))
    rem_min = float(np.nansum(df_sd["REM"].to_numpy(dtype=float)))
    total = wake_min + nrem_min + rem_min
    if total <= 0:
        return np.nan
    return 100.0 * wake_min / total


def plot_sd_period_stages_per_mouse(
    pdf: PdfPages,
    mouse_id: str,
    group: str,
    df_sd_period: pd.DataFrame,
    sd_start_zt: float,
    sd_end_zt: float,
    title_prefix: str = "SD period stages"
) -> None:
    if df_sd_period is None or df_sd_period.empty:
        return

    eff = compute_sd_efficiency_wake_percent(df_sd_period)

    x = df_sd_period["t_rel"].to_numpy(dtype=float)
    wake = df_sd_period["Wake"].to_numpy(dtype=float)
    nrem = df_sd_period["NREM"].to_numpy(dtype=float)
    rem = df_sd_period["REM"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(10.5, 4.2))
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(x, wake, label="Wake (min/h)", lw=2)
    ax.plot(x, nrem, label="NREM (min/h)", lw=2)
    ax.plot(x, rem, label="REM (min/h)", lw=2)

    ax.set_ylim(0, 60)
    ax.set_xlabel("Hours from SD start (h)")
    ax.set_ylabel("Duration (min/h)")

    dur_h = sd_duration_hours(sd_start_zt, sd_end_zt)
    ax.set_xlim(0, max(dur_h, 1))
    ax.set_xticks(list(range(0, dur_h + 1, 1)))

    ax.legend(loc="upper right", frameon=False)
    despine_keep_xy(ax)

    eff_txt = "n/a" if not np.isfinite(eff) else f"{eff:.1f}%"
    ax.set_title(f"{title_prefix} | Mouse={mouse_id} ({group}) | SD efficiency (Wake%)={eff_txt}")

    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _stack_sd_period_arrays(dfs: List[pd.DataFrame], col: str, n_bins: int) -> np.ndarray:
    if not dfs:
        return np.empty((0, n_bins), dtype=float)
    mats = []
    for df in dfs:
        arr = np.full(n_bins, np.nan, dtype=float)
        if df is None or df.empty:
            mats.append(arr)
            continue
        for t, v in zip(df["t_rel"].to_numpy(dtype=float), df[col].to_numpy(dtype=float)):
            idx = int(round(float(t)))
            if 0 <= idx < n_bins:
                arr[idx] = float(v)
        mats.append(arr)
    return np.vstack(mats)


def plot_sd_period_stages_group_mean(
    pdf: PdfPages,
    sd_period_by_group: Dict[str, List[pd.DataFrame]],
    sd_start_zt: float,
    sd_end_zt: float,
    groups_to_plot: Optional[List[str]] = None,
    title: str = "SD period stages (group mean ± SEM)"
) -> None:
    dur_h = sd_duration_hours(sd_start_zt, sd_end_zt)
    n_bins = max(dur_h, 1)
    x = np.arange(n_bins, dtype=float)

    fig = plt.figure(figsize=(12.5, 4.5))
    gs = fig.add_gridspec(1, 3, wspace=0.35)

    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cols = [("Wake", "Wake (min/h)"), ("NREM", "NREM (min/h)"), ("REM", "REM (min/h)")]

    group_keys = list(sd_period_by_group.keys())
    if groups_to_plot is not None:
        group_keys = [g for g in groups_to_plot if g in sd_period_by_group]

    for ax, (col, ylabel) in zip(axes, cols):
        for g in group_keys:
            mats = _stack_sd_period_arrays(sd_period_by_group.get(g, []), col=col, n_bins=n_bins)
            if mats.size == 0:
                continue
            mean = np.nanmean(mats, axis=0)
            sem = stats.sem(mats, axis=0, nan_policy="omit")
            ax.plot(x, mean, lw=2, label=f"{g} (n={mats.shape[0]})")
            ax.fill_between(x, mean - sem, mean + sem, alpha=0.2)

        ax.set_title(col)
        ax.set_xlabel("Hours from SD start (h)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 60)
        ax.set_xlim(0, max(n_bins - 1, 0))
        ax.set_xticks(list(range(0, n_bins, 1)))
        ax.legend(loc="upper right", frameon=False)
        despine_keep_xy(ax)

    fig.suptitle(title)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# -----------------------------
# plotting (BL vs SD pages)
# -----------------------------
def add_ld_bar_above_xaxis(ax: plt.Axes, zt_by_hour: np.ndarray, y_ax: float = 0.02, h_ax: float = 0.04) -> None:
    """Draw LD bar just above x-axis in axis coordinates."""
    zt = np.asarray(zt_by_hour, dtype=float)
    n = min(len(zt), 24)
    for h in range(n):
        h_mod = float(zt[h]) % 24.0
        color = "gold" if 0 <= h_mod < 12 else "black"
        ax.add_patch(Rectangle(
            (h, y_ax), 1, h_ax,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
            facecolor=color,
            edgecolor="none"
        ))


def pick_quant_items(quant_res: List[Tuple[str, float, float]]) -> Tuple[Optional[Tuple[str, float, float]], Optional[Tuple[str, float, float]]]:
    """Pick one NREM metric and one DELTA metric from quant_res."""
    q_delta = None
    q_nrem = None
    for q in quant_res:
        name_u = str(q[0]).upper()
        if ("DELTA" in name_u) and (q_delta is None):
            q_delta = q
        if ("NREM" in name_u) and ("DELTA" not in name_u) and (q_nrem is None):
            q_nrem = q
    if q_nrem is None:
        for q in quant_res:
            if "DELTA" not in str(q[0]).upper():
                q_nrem = q
                break
    return q_nrem, q_delta


def plot_bar_bl_sd(ax: plt.Axes, b: float, s: float, title: str, ylabel: str) -> None:
    """2-category bar: Baseline vs SD."""
    vals = np.array([b, s], dtype=float)
    ax.bar([0], [vals[0]], color="gray", alpha=0.7)
    ax.bar([1], [vals[1]], color="red", alpha=0.7)
    if np.isfinite(vals[0]) and np.isfinite(vals[1]):
        ax.plot([0, 1], [vals[0], vals[1]], "ko-", alpha=0.6, markersize=4)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Baseline", "SD"])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)

    y_max = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
    if not np.isfinite(y_max) or y_max <= 0:
        y_max = 1.0
    ax.set_ylim(0, y_max * 1.25)
    despine_keep_xy(ax)


def draw_mouse_page(
    pdf: PdfPages,
    mouse_id: str,
    group: str,
    df_bl: pd.DataFrame,
    df_sd: pd.DataFrame,
    sd_start_zt: float,
    sd_end_zt: float,
    quant_res: List[Tuple[str, float, float]],
):
    """
    1 page:
      left-top: NREM time series
      right-top: NREM bar (BL vs SD)
      left-bottom: Delta time series
      right-bottom: Delta bar (BL vs SD)
    """
    fig = plt.figure(figsize=(14, 6.5))
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        width_ratios=[1.35, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.35, hspace=0.30
    )

    x = df_bl["ZT_bin"].to_numpy(dtype=float)
    zt_bl = df_bl["ZT"].to_numpy(dtype=float)
    zt_sd = df_sd["ZT"].to_numpy(dtype=float)
    mask_sd = is_in_sd_window(zt_sd, sd_start_zt, sd_end_zt)

    def plot_trace(ax: plt.Axes, col: str, ylabel: str, show_xlabel: bool):
        # --- align lengths (BL and SD may have different number of binned hours) ---
        L = min(len(df_bl), len(df_sd))
        if L <= 0:
            return  # nothing to plot

        x = df_bl["ZT_bin"].to_numpy(dtype=float)[:L]
        zt_bl = df_bl["ZT"].to_numpy(dtype=float)[:L]
        zt_sd = df_sd["ZT"].to_numpy(dtype=float)[:L]

        y_bl = df_bl[col].to_numpy(dtype=float)[:L]
        y_sd = df_sd[col].to_numpy(dtype=float)[:L].copy()

        mask_sd = is_in_sd_window(zt_sd, sd_start_zt, sd_end_zt)
        y_sd[mask_sd] = np.nan

        ax.plot(x, y_bl, color="k", alpha=0.6, label="Baseline")
        ax.plot(x, y_sd, color="r", lw=2, label="SD")

        ax.set_ylabel(ylabel)

        # x-axis: still show 0..24 ticks, but limit to available range
        ax.set_xlim(0, 24)
        ax.set_xticks(XTICKS_0_24)
        if show_xlabel:
            ax.set_xlabel("Time (h)")

        ax.set_ylim(bottom=0)

        # LD bar uses baseline ZT (trimmed to L)
        add_ld_bar_above_xaxis(ax, zt_bl)

        despine_keep_xy(ax)


    ax_ts1 = fig.add_subplot(gs[0, 0])
    plot_trace(ax_ts1, "NREM", "NREM (min/h)", show_xlabel=False)
    ax_ts1.set_title(f"Mouse: {mouse_id}  Group: {group}")
    ax_ts1.legend(loc="upper right", frameon=False)

    ax_ts2 = fig.add_subplot(gs[1, 0])
    plot_trace(ax_ts2, "Delta", "Delta density (%)", show_xlabel=True)

    q_nrem, q_delta = pick_quant_items(quant_res)
    b_nrem = q_nrem[1] if q_nrem is not None else np.nan
    s_nrem = q_nrem[2] if q_nrem is not None else np.nan
    b_del = q_delta[1] if q_delta is not None else np.nan
    s_del = q_delta[2] if q_delta is not None else np.nan
    title_nrem = q_nrem[0] if q_nrem is not None else "NREM"
    title_delta = q_delta[0] if q_delta is not None else "Delta"

    ax_bar1 = fig.add_subplot(gs[0, 1])
    plot_bar_bl_sd(ax_bar1, b_nrem, s_nrem, title=title_nrem, ylabel="NREM (min/h)")

    ax_bar2 = fig.add_subplot(gs[1, 1])
    plot_bar_bl_sd(ax_bar2, b_del, s_del, title=title_delta, ylabel="Delta density (%)")

    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def draw_group_summary_page(
    pdf: PdfPages,
    ts_store: Dict[str, Dict[str, List[np.ndarray]]],
    zt_template: Optional[np.ndarray],
    stats_data: Dict[str, Dict[str, List[float]]],
    sd_start_zt: float,
    sd_end_zt: float,
    title: str = "Group summary",
):
    """
    Final summary page for ONE group:
      left-top: NREM mean±SEM
      right-top: NREM quant bar mean±SEM (BL vs SD)
      left-bottom: Delta mean±SEM
      right-bottom: Delta quant bar mean±SEM (BL vs SD)
    """
    fig = plt.figure(figsize=(14, 6.5))
    fig.suptitle(title)
    gs = fig.add_gridspec(
        nrows=2, ncols=2,
        width_ratios=[1.35, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.35, hspace=0.30
    )

    def mean_sem(arr_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        arr_list: list of 1D arrays with possibly different lengths (<=24).
        Returns mean and SEM arrays of length 24 with NaN padding.
        """
        if not arr_list:
            return np.full(24, np.nan), np.full(24, np.nan)

        A = np.full((len(arr_list), 24), np.nan, dtype=float)
        for i, a in enumerate(arr_list):
            if a is None:
                continue
            a = np.asarray(a, dtype=float).ravel()
            L = min(len(a), 24)
            if L > 0:
                A[i, :L] = a[:L]

        m = np.nanmean(A, axis=0)
        se = stats.sem(A, axis=0, nan_policy="omit")
        return m, se


    def plot_mean_sem(ax: plt.Axes, metric: str, ylabel: str, show_xlabel: bool):
        bl_list = ts_store.get(metric, {}).get("bl", [])
        sd_list = ts_store.get(metric, {}).get("sd", [])
        m_bl, se_bl = mean_sem(bl_list)
        m_sd, se_sd = mean_sem(sd_list)

        # Make 0..24 axis (25 points). Always pad to length 25.
        x25 = np.arange(25, dtype=float)

        # m_* and se_* are length 24 -> extend to 25 by repeating the last point
        m_bl25 = np.r_[m_bl[:24], m_bl[23] if np.isfinite(m_bl[23]) else np.nan]
        m_sd25 = np.r_[m_sd[:24], m_sd[23] if np.isfinite(m_sd[23]) else np.nan]
        se_bl25 = np.r_[se_bl[:24], se_bl[23] if np.isfinite(se_bl[23]) else np.nan]
        se_sd25 = np.r_[se_sd[:24], se_sd[23] if np.isfinite(se_sd[23]) else np.nan]

        ax.plot(x25, m_bl25, color="k", lw=2, label="Baseline (mean)")
        ax.fill_between(x25, m_bl25 - se_bl25, m_bl25 + se_bl25, color="k", alpha=0.15)

        ax.plot(x25, m_sd25, color="r", lw=2, label="SD (mean)")
        ax.fill_between(x25, m_sd25 - se_sd25, m_sd25 + se_sd25, color="r", alpha=0.15)


        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 24)
        ax.set_xticks(XTICKS_0_24)
        if show_xlabel:
            ax.set_xlabel("Time (h)")

        ax.set_ylim(bottom=0)
        if zt_template is not None and len(zt_template) >= 24:
            add_ld_bar_above_xaxis(ax, zt_template[:24])
        despine_keep_xy(ax)

    ax_ts1 = fig.add_subplot(gs[0, 0])
    plot_mean_sem(ax_ts1, "NREM", "NREM (min/h)", show_xlabel=False)
    ax_ts1.set_title("Group summary (mean ± SEM)")
    ax_ts1.legend(loc="upper right", frameon=False)

    ax_ts2 = fig.add_subplot(gs[1, 0])
    plot_mean_sem(ax_ts2, "Delta", "Delta density (%)", show_xlabel=True)

    # pick keys for bar panels
    key_delta = None
    key_nrem = None
    for k in stats_data.keys():
        ku = str(k).upper()
        if ("DELTA" in ku) and (key_delta is None):
            key_delta = k
        if ("NREM" in ku) and ("DELTA" not in ku) and (key_nrem is None):
            key_nrem = k
    if key_nrem is None:
        for k in stats_data.keys():
            if "DELTA" not in str(k).upper():
                key_nrem = k
                break

    def bar_mean_sem(ax: plt.Axes, key: Optional[str], title_: str, ylabel_: str):
        if key is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Baseline", "SD"])
            despine_keep_xy(ax)
            return

        v_b = np.asarray(stats_data[key]["bl"], dtype=float)
        v_s = np.asarray(stats_data[key]["sd"], dtype=float)
        L = min(len(v_b), len(v_s))
        v_b = v_b[:L]
        v_s = v_s[:L]

        m_b = np.nanmean(v_b) if L else np.nan
        m_s = np.nanmean(v_s) if L else np.nan
        se_b = stats.sem(v_b, nan_policy="omit") if L > 1 else np.nan
        se_s = stats.sem(v_s, nan_policy="omit") if L > 1 else np.nan

        ax.bar([0], [m_b], yerr=[se_b], capsize=4, color="gray", alpha=0.7)
        ax.bar([1], [m_s], yerr=[se_s], capsize=4, color="red", alpha=0.7)

        for b, s in zip(v_b, v_s):
            if np.isfinite(b) and np.isfinite(s):
                ax.plot([0, 1], [b, s], "ko-", alpha=0.25, markersize=3)

        if L > 1:
            _, p = stats.ttest_rel(v_b, v_s, nan_policy="omit")
            if np.isfinite(p):
                ax.text(0.5, 0.95, f"p={p:.3g}", transform=ax.transAxes, ha="center", va="top", fontsize=9)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Baseline", "SD"])
        ax.set_title(title_)
        ax.set_ylabel(ylabel_)
        ax.set_ylim(bottom=0)

        y_max = np.nanmax([m_b + (se_b if np.isfinite(se_b) else 0),
                           m_s + (se_s if np.isfinite(se_s) else 0)])
        if not np.isfinite(y_max) or y_max <= 0:
            y_max = 1.0
        ax.set_ylim(0, y_max * 1.25)

        despine_keep_xy(ax)

    ax_bar1 = fig.add_subplot(gs[0, 1])
    bar_mean_sem(ax_bar1, key_nrem, title_=(key_nrem if key_nrem else "NREM"), ylabel_="NREM (min/h)")

    ax_bar2 = fig.add_subplot(gs[1, 1])
    bar_mean_sem(ax_bar2, key_delta, title_=(key_delta if key_delta else "Delta"), ylabel_="Delta density (%)")

    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# -----------------------------
# main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config_SD.json")
    parser.add_argument("--output", default="sd_analysis_report.pdf")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    proj_p = cfg["project_params"]
    sd_p = cfg["sd_params"]

    # SD intended window (optional; for missing SD data padding)
    desired_sd_start_dt = None
    desired_sd_end_dt = None
    if "sd_start_datetime" in sd_p and "sd_end_datetime" in sd_p:
        desired_sd_start_dt = pd.to_datetime(sd_p["sd_start_datetime"]).to_pydatetime()
        desired_sd_end_dt = pd.to_datetime(sd_p["sd_end_datetime"]).to_pydatetime()


    # MUST define before use
    groups_to_compare = [str(g).strip() for g in proj_p.get("groups_to_compare", []) if str(g).strip()]
    control_group = str(proj_p.get("control_group", "")).strip()

    ld_cycle = proj_p["ld_cycle"]
    ld_start_h = int(ld_cycle.split("/")[0])
    epoch_len = int(proj_p["epoch_len_sec"])
    res_dir_name = proj_p.get("result_dir_name", "result")
    exclude_mouse = set(proj_p.get("exclude_mouse_list", []))

    sd_start_zt = float(sd_p["sd_start_zt"])
    sd_end_zt = float(sd_p["sd_end_zt"])
    quant_wins = sd_p["quant_windows"]

    pdf = PdfPages(args.output)

    # SD period group store
    sd_period_by_group: Dict[str, List[pd.DataFrame]] = {}

    # group-wise stores for final summary
    stats_data_by_group: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    ts_store_by_group: Dict[str, Dict[str, Dict[str, List[np.ndarray]]]] = {}

    zt_template: Optional[np.ndarray] = None

    def _ensure_group_store(g: str) -> None:
        if g not in stats_data_by_group:
            stats_data_by_group[g] = {k: {"bl": [], "sd": []} for k in quant_wins.keys()}
        if g not in ts_store_by_group:
            ts_store_by_group[g] = {"NREM": {"bl": [], "sd": []}, "Delta": {"bl": [], "sd": []}}

    # sessions
    for session in cfg["sessions"]:
        mode = session.get("mode", "continuous")

        pairing_mode: Optional[str] = None
        sd_map: Optional[Dict[str, Path]] = None
        sd_map_by_group: Optional[Dict[str, List[Path]]] = None

        if mode == "continuous":
            sd_dt = pd.to_datetime(session["sd_start_datetime"]).to_pydatetime()
            bl_dt = sd_dt - timedelta(days=1)

            data_dir_list = session.get("data_dir_list", [])
            if data_dir_list:
                rec_dirs = list_rec_dirs_from_data_dir_list(data_dir_list)
            else:
                root = Path(session["root_dir"])
                rec_dirs = [p for p in root.glob("raw_data/202*/") if (p / "data" / "mouse.info.csv").exists()]

        elif mode == "separate":
            bl_info = session["baseline"]
            sd_info = session["sd"]

            bl_dt = pd.to_datetime(bl_info["start_datetime"]).to_pydatetime()
            sd_dt = pd.to_datetime(sd_info["start_datetime"]).to_pydatetime()

            bl_list = bl_info.get("data_dir_list", [])
            sd_list = sd_info.get("data_dir_list", [])
            if not bl_list or not sd_list:
                raise ValueError("mode='separate' requires baseline.data_dir_list and sd.data_dir_list")

            bl_rec_dirs = list_rec_dirs_from_data_dir_list(bl_list)
            sd_rec_dirs = list_rec_dirs_from_data_dir_list(sd_list)

            if not groups_to_compare:
                print("[WARN] groups_to_compare is empty -> fallback to exact name pairing")
                sd_map = {p.name: p for p in sd_rec_dirs}
                pairing_mode = "name"
            else:
                sd_map_by_group = build_rec_dir_map_by_group(sd_rec_dirs, groups_to_compare, label="SD")
                pairing_mode = "group"

            rec_dirs = bl_rec_dirs

        else:
            print(f"[WARN] Unknown mode: {mode}")
            continue

        # per-rec loop (CRITICAL: per-mouse loop is inside here)
        for rec_dir in rec_dirs:
            data_dir = rec_dir / "data"
            try:
                _, _, mouse_df = read_metadata(data_dir)
            except Exception as e:
                print(f"[WARN] read_metadata failed for {rec_dir}: {e}")
                continue

            # determine SD rec_dir for this baseline rec_dir
            if mode == "separate":
                if pairing_mode == "name":
                    sd_rec_dir = sd_map.get(rec_dir.name, None) if sd_map is not None else None
                    if sd_rec_dir is None:
                        print(f"[WARN] SD rec_dir not found for {rec_dir.name}")
                        continue
                else:
                    gkey = extract_group_from_rec_name(rec_dir.name, groups_to_compare)
                    if gkey is None:
                        print(f"[WARN] Could not extract group from BL rec_dir.name='{rec_dir.name}' using groups_to_compare={groups_to_compare}")
                        continue
                    cand_list = sd_map_by_group.get(gkey, []) if sd_map_by_group is not None else []
                    if not cand_list:
                        print(f"[WARN] SD rec_dir not found for group='{gkey}' (BL rec='{rec_dir.name}')")
                        continue
                    sd_rec_dir = cand_list.pop(0)
                    sd_map_by_group[gkey] = cand_list
                    if sd_rec_dir.name != rec_dir.name:
                        print(f"[WARN] Paired by group='{gkey}': BL='{rec_dir.name}'  SD='{sd_rec_dir.name}'")
            else:
                sd_rec_dir = rec_dir

            # per-mouse loop
            for _, row in mouse_df.iterrows():
                mid = str(row["Mouse ID"]).strip()
                dev = str(row["Device label"]).strip()
                grp = str(row["Mouse group"]).strip()
                stats_rep = str(row.get("Stats report", "")).strip().upper()

                if mid in exclude_mouse:
                    continue
                if stats_rep in ["NO", "FALSE", "0", "N"]:
                    continue

                bl_data = load_and_process_mouse(rec_dir, dev, epoch_len, res_dir_name)
                if bl_data is None:
                    continue

                if mode == "continuous":
                    sd_data = bl_data
                else:
                    sd_data = load_and_process_mouse(sd_rec_dir, dev, epoch_len, res_dir_name)
                    if sd_data is None:
                        continue

                df_bl = align_and_bin(bl_data, bl_dt, epoch_len, ld_start_h)
                if desired_sd_start_dt is not None and desired_sd_end_dt is not None:
                    df_sd = align_and_bin_sd_with_padding(
                        data_dict=sd_data,
                        desired_sd_start_dt=desired_sd_start_dt,
                        desired_sd_end_dt=desired_sd_end_dt,
                        actual_sd_start_dt=sd_dt,   # sessions["sd"]["start_datetime"]
                        epoch_len=epoch_len,
                        ld_start_h=ld_start_h,
                    )
                else:
                    df_sd = align_and_bin(sd_data, sd_dt, epoch_len, ld_start_h)

                if df_bl.empty or df_sd.empty:
                    continue

                if zt_template is None:
                    zt_template = df_bl["ZT"].to_numpy(dtype=float)[:24]

                mask_sd_hr = is_in_sd_window(df_sd["ZT"].to_numpy(dtype=float), sd_start_zt, sd_end_zt)

                nrem_bl = df_bl["NREM"].to_numpy(dtype=float)[:24]
                nrem_sd = df_sd["NREM"].to_numpy(dtype=float)[:24].copy()
                nrem_sd[mask_sd_hr[:len(nrem_sd)]] = np.nan

                delta_bl = df_bl["Delta"].to_numpy(dtype=float)[:24]
                delta_sd = df_sd["Delta"].to_numpy(dtype=float)[:24].copy()
                delta_sd[mask_sd_hr[:len(delta_sd)]] = np.nan

                _ensure_group_store(grp)
                ts_store_by_group[grp]["NREM"]["bl"].append(nrem_bl)
                ts_store_by_group[grp]["NREM"]["sd"].append(nrem_sd)
                ts_store_by_group[grp]["Delta"]["bl"].append(delta_bl)
                ts_store_by_group[grp]["Delta"]["sd"].append(delta_sd)

                # quantification
                quant_res: List[Tuple[str, float, float]] = []
                for win_name, win_cfg in quant_wins.items():
                    target_col = "Delta" if ("DELTA" in str(win_name).upper()) else str(win_cfg["stage"])
                    zs, ze = float(win_cfg["zt_start"]), float(win_cfg["zt_end"])

                    def get_mean(df: pd.DataFrame) -> float:
                        mask = (df["ZT"] >= zs) & (df["ZT"] < ze)
                        if not mask.any():
                            return np.nan
                        return float(df.loc[mask, target_col].mean())

                    val_b = get_mean(df_bl)
                    val_s = get_mean(df_sd)
                    quant_res.append((win_name, val_b, val_s))

                    if np.isfinite(val_b) and np.isfinite(val_s):
                        stats_data_by_group[grp][win_name]["bl"].append(val_b)
                        stats_data_by_group[grp][win_name]["sd"].append(val_s)

                # SD period plot + store
                df_sd_period = extract_sd_period_bins(df_sd, sd_start_zt, sd_end_zt)
                if not df_sd_period.empty:
                    plot_sd_period_stages_per_mouse(
                        pdf=pdf,
                        mouse_id=mid,
                        group=grp,
                        df_sd_period=df_sd_period,
                        sd_start_zt=sd_start_zt,
                        sd_end_zt=sd_end_zt,
                        title_prefix="SD period stages"
                    )
                    sd_period_by_group.setdefault(grp, []).append(df_sd_period)

                # per-mouse page
                draw_mouse_page(
                    pdf=pdf,
                    mouse_id=mid,
                    group=grp,
                    df_bl=df_bl,
                    df_sd=df_sd,
                    sd_start_zt=sd_start_zt,
                    sd_end_zt=sd_end_zt,
                    quant_res=quant_res,
                )

        # warn unused SD dirs after session
        if mode == "separate" and pairing_mode == "group" and sd_map_by_group is not None:
            unused = [(g, [p.name for p in lst]) for g, lst in sd_map_by_group.items() if lst]
            if unused:
                print("[WARN] Unused SD rec_dirs remain (not paired):")
                for g, names in unused:
                    print(f"  group='{g}': {names}")

    # group summary pages: one page per group
    groups_in_data = list(ts_store_by_group.keys())
    if groups_to_compare:
        ordered = [g for g in groups_to_compare if g in ts_store_by_group]
        for g in groups_in_data:
            if g not in ordered:
                ordered.append(g)
    else:
        ordered = groups_in_data

    for g in ordered:
        draw_group_summary_page(
            pdf=pdf,
            ts_store=ts_store_by_group[g],
            zt_template=zt_template,
            stats_data=stats_data_by_group[g],
            sd_start_zt=sd_start_zt,
            sd_end_zt=sd_end_zt,
            title=f"Group summary: {g}"
        )

    # SD period group mean page (optional)
    plot_sd_period_stages_group_mean(
        pdf=pdf,
        sd_period_by_group=sd_period_by_group,
        sd_start_zt=sd_start_zt,
        sd_end_zt=sd_end_zt,
        groups_to_plot=groups_to_compare if groups_to_compare else None,
        title="SD period stages (group mean ± SEM)"
    )

    pdf.close()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

