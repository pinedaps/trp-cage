#!/usr/bin/env python3
"""
saxs_plot.py — SAXS I(q) and Sig(q) plotter.

Supports any number of q-range groups (detector distances) in a single folder.
For each folder in --data the script creates:

  <folder>/plots/
    overlay/          one figure per q-range group, all samples overlaid
    individuals/      one figure per sample per q-range
    overlap/
      overlay/        all sample series with all ranges on the same axes
      individuals/    per-sample figure with all ranges overlaid
    stitched/
      overlay/        all chain-stitched curves overlaid
      individuals/    per-sample stitched curve + diagnostic

Usage
-----
    python plot_saxs.py --data 260813,260820 --base-dir saxs/
    python plot_saxs.py --data Preliminary_data_260721 --base-dir saxs/ --qcut 0.05
    python plot_saxs.py --data 260813 --base-dir saxs/ --normalize-exposure

Notes
-----
SAXS .dat files are already flux/monitor-normalised by the beamline reduction
pipeline, so additional exposure-time normalisation is off by default.
Use --normalize-exposure to opt in.
"""

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

# ── Constants ─────────────────────────────────────────────────────────────────
MW_DA         = 2210.5   # g/mol  (Trp-cage)
_SKIP_SUF     = ('_sub', '_merged', '_azimAvg', '_azimavg', '_azimaVg')
_DIST_CLUSTER = 1.15     # two distances are the same range if ratio < this
_PLOT_SNR     = False    # set True via --snr

# ── Plotting style ────────────────────────────────────────────────────────────
plt.rcParams.update({'font.family': 'sans-serif'})
LW     = 0.75
DPI    = 150
A_GRID = 0.3
FS_LBL = 13
FS_TK  = 12
FS_LEG = 9
FS_TTL = 12


# ── Unit helpers ──────────────────────────────────────────────────────────────

def mg_to_uM(mg_mL: float) -> float:
    return mg_mL / MW_DA * 1e6


# ── Header parsing ────────────────────────────────────────────────────────────

def parse_header(filepath: Path) -> tuple[dict, list[str]]:
    meta: dict[str, str] = {}
    data_lines: list[str] = []
    n_sep = 0
    with open(filepath, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.startswith('####'):
                n_sep += 1
                continue
            if n_sep < 2:
                m = re.match(r'#\s+(\S+)\s+(.*)', line)
                if m:
                    meta[m.group(1)] = m.group(2).strip()
            else:
                if stripped and not stripped.startswith('q('):
                    data_lines.append(stripped)
    return meta, data_lines


def parse_comment(raw: str) -> dict:
    """
    Decode Comment field → structured dict.

    Fields: position (well code), type, label, conc_mg, conc_uM.
    """
    raw = raw.strip().rstrip('-').strip()
    m = re.match(r'^([A-Za-z]?\d+)\(([^)]+)\)', raw)
    if m:
        position = m.group(1)
        inner    = m.group(2).strip()
    else:
        position = ''
        inner    = raw

    lo = inner.lower()

    if re.search(r'\bmq\b|mqw|\bmilli.?q\b|\bmw\b', lo):
        return dict(position=position, type='mq', label='MQ water',
                    conc_mg=None, conc_uM=None)
    if 'buffer' in lo:
        return dict(position=position, type='buffer', label='buffer',
                    conc_mg=None, conc_uM=None)

    m_per = re.match(r'(?:tc\s*)?per(\d*)', lo)
    if m_per:
        num = m_per.group(1)
        return dict(position=position, type='per',
                    label=f'permeate {num}'.rstrip(),
                    conc_mg=None, conc_uM=None)

    m_ret = re.match(r'(?:tc\s*)?ret(\d*)', lo)
    if m_ret:
        num = m_ret.group(1)
        return dict(position=position, type='ret',
                    label=f'retentate {num}'.rstrip(),
                    conc_mg=None, conc_uM=None)

    m_tc = re.search(r'tc[\s_]*((\d+)p(\d+))', inner, re.IGNORECASE)
    if m_tc:
        conc_mg = float(m_tc.group(1).replace('p', '.'))
        conc_uM = mg_to_uM(conc_mg)
        return dict(position=position, type='tc',
                    label=f'TC {conc_mg:g} mg/mL ({conc_uM:.0f} µM)',
                    conc_mg=conc_mg, conc_uM=conc_uM)

    return dict(position=position, type='unknown', label=inner,
                conc_mg=None, conc_uM=None)


def make_label(meta: dict) -> tuple[str, dict]:
    sample = parse_comment(meta.get('Comment', ''))
    try:
        temp    = float(meta.get('Temperature-TC', meta.get('Temperature', '')))
        t_str   = f'{temp:.0f}°C'
    except (ValueError, TypeError):
        t_str   = '20°C'
    return f'{sample["label"]}, {t_str}', sample


def load_saxs(path: Path) -> dict:
    meta, data_lines = parse_header(path)
    q, I, sig = [], [], []
    for line in data_lines:
        parts = line.split()
        if len(parts) >= 3:
            try:
                q.append(float(parts[0]))
                I.append(float(parts[1]))
                sig.append(float(parts[2]))
            except ValueError:
                continue
    label, sample = make_label(meta)
    return dict(
        q=np.array(q), I=np.array(I), sig=np.array(sig),
        meta=meta, label=label, sample=sample,
        exposure=float(meta.get('ExposureTime', 1.0)),
        dist=float(meta.get('SampleDistance', 0.0)),
        qrange='',          # filled in by cluster_qranges
        path=path, name=path.stem,
    )


def _skip(name: str) -> bool:
    return any(s in name for s in _SKIP_SUF)


# ── Q-range clustering ────────────────────────────────────────────────────────

def cluster_qranges(samples: list) -> dict[str, list]:
    """
    Group samples by SampleDistance using ratio-based clustering.

    range_1 = largest distance = lowest q
    range_N = smallest distance = highest q

    Assigns s['qrange'] in place.  Returns ordered dict {label: [samples]}.
    """
    if not samples:
        return {}

    dists = sorted({s['dist'] for s in samples})

    # Merge distances within _DIST_CLUSTER ratio
    clusters: list[list[float]] = [[dists[0]]]
    for d in dists[1:]:
        if d / clusters[-1][-1] < _DIST_CLUSTER:
            clusters[-1].append(d)
        else:
            clusters.append([d])

    # Sort clusters largest distance first (= lowest q first)
    clusters.sort(key=lambda c: -np.mean(c))

    groups: dict[str, list] = {}
    for i, cl in enumerate(clusters):
        label = f'range_{i + 1}'
        lo_d  = min(cl) * 0.9
        hi_d  = max(cl) * 1.1
        groups[label] = []
        for s in samples:
            if lo_d <= s['dist'] <= hi_d:
                s['qrange'] = label
                groups[label].append(s)

    n = len(clusters)
    if n == 2:
        # Rename for clarity when there are exactly two ranges
        groups['low_q']  = groups.pop('range_1')
        groups['high_q'] = groups.pop('range_2')
        for s in groups['low_q']:
            s['qrange'] = 'low_q'
        for s in groups['high_q']:
            s['qrange'] = 'high_q'

    return groups


# ── Blank subtraction ─────────────────────────────────────────────────────────

def _parse_blank_type(s: str) -> tuple[str, str]:
    """
    Parse a blank type string like 'perm3', 'per3', 'ret2', 'mq' into
    (type, number).  Returns ('', '') if unrecognised.
    """
    lo = s.lower().strip()
    m = re.match(r'(?:permeate|perm|per)(\d*)', lo)
    if m:
        return 'per', m.group(1)
    m = re.match(r'ret(?:entate)?(\d*)', lo)
    if m:
        return 'ret', m.group(1)
    if re.search(r'\bmq\b|mqw|\bmilli.?q\b', lo):
        return 'mq', ''
    if 'buffer' in lo:
        return 'buffer', ''
    return lo, ''


def _filter_by_blank_type(samples: list, blank_type: str) -> list:
    """Select blank samples from *samples* using a type string (e.g. 'perm3')."""
    typ, num = _parse_blank_type(blank_type)
    if not typ:
        return []
    return [s for s in samples
            if s['sample']['type'] == typ
            and (not num or num in s['sample']['label'])]


def assign_qranges_from_ref(samples: list, ref_range_groups: dict) -> None:
    """Assign qrange labels to samples by nearest mean distance in ref_range_groups."""
    cluster_means = {
        label: float(np.mean([s['dist'] for s in slist]))
        for label, slist in ref_range_groups.items()
    }
    for s in samples:
        closest = min(cluster_means, key=lambda l: abs(s['dist'] - cluster_means[l]))
        s['qrange'] = closest


def _sample_temp(s: dict) -> str:
    """Temperature string extracted from sample metadata."""
    try:
        temp = float(s['meta'].get('Temperature-TC', s['meta'].get('Temperature', '')))
        return f'{temp:.0f}°C'
    except (ValueError, TypeError):
        return '20°C'


def subtract_blank(samples: list, blank_samples: list) -> list:
    """
    Subtract blank from each sample; propagate uncertainties in quadrature.

    Blanks are matched by (qrange, temperature); falls back to qrange-only if
    no temperature-matched blank exists.
    blank_samples must already have 'qrange' assigned matching the main data.
    Returns a new list (blank samples are excluded).
    """
    blank_by_range_temp: dict[tuple, list] = {}
    blank_by_range: dict[str, list] = {}
    for b in blank_samples:
        t = _sample_temp(b)
        blank_by_range_temp.setdefault((b['qrange'], t), []).append(b)
        blank_by_range.setdefault(b['qrange'], []).append(b)

    blank_ids = {id(b) for b in blank_samples}
    result = []
    for s in samples:
        if id(s) in blank_ids:
            continue
        t      = _sample_temp(s)
        blanks = blank_by_range_temp.get((s['qrange'], t)) \
                 or blank_by_range.get(s['qrange'], [])
        if not blanks:
            result.append(s)
            continue

        q_t = s['q']
        I_bl_list, sig2_bl_list = [], []
        for b in blanks:
            fi = interp1d(b['q'], b['I'],   kind='linear', bounds_error=False, fill_value=np.nan)
            fs = interp1d(b['q'], b['sig'], kind='linear', bounds_error=False, fill_value=np.nan)
            I_bl_list.append(fi(q_t))
            sig2_bl_list.append(fs(q_t) ** 2)

        I_bl   = np.nanmean(I_bl_list,   axis=0)
        sig_bl = np.sqrt(np.nanmean(sig2_bl_list, axis=0))

        s_new = dict(s)
        s_new['I']   = s['I']   - I_bl
        s_new['sig'] = np.sqrt(s['sig'] ** 2 + sig_bl ** 2)
        result.append(s_new)

    return result


# ── Output directory helpers ───────────────────────────────────────────────────

def _versioned_suffix(folder: Path, stem: str, suffix: str) -> str:
    """Return an empty string or '_YYYYMMDD' so that stem+suffix doesn't collide."""
    base = folder / f'{stem}{suffix}'
    if base.exists():
        return f'_{datetime.now().strftime("%Y%m%d")}'
    return ''


def make_plots_dir(folder: Path, suffix: str = '', ts: str = '') -> Path:
    base = folder / f'plots{suffix}{ts}'
    base.mkdir(parents=True, exist_ok=True)
    return base


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── Axis styling ──────────────────────────────────────────────────────────────

def _make_Isnr_fig(w, h):
    """Create figure with I(q) panel and, if _PLOT_SNR, a second SNR panel."""
    if _PLOT_SNR:
        fig, (ax_I, ax_snr) = plt.subplots(2, 1, figsize=(w, h), sharex=True, dpi=DPI)
    else:
        fig, ax_I = plt.subplots(1, 1, figsize=(w, h * 0.6), dpi=DPI)
        ax_snr = None
    return fig, ax_I, ax_snr


def _style_pair(ax_I, ax_snr, title=None, ylabel_I=r'$I(q)$ [a.u.]'):
    axes = [ax_I] if ax_snr is None else [ax_I, ax_snr]
    for ax in axes:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, alpha=A_GRID)
        ax.tick_params(labelsize=FS_TK)
    ax_I.set_ylabel(ylabel_I, fontsize=FS_LBL)
    if ax_snr is not None:
        ax_snr.set_ylabel(r'$I(q)\,/\,\sigma(q)$', fontsize=FS_LBL)
        ax_snr.set_xlabel(r'$q$ [$\mathrm{\AA}^{-1}$]', fontsize=FS_LBL)
        ax_snr.axhline(1, color='gray', lw=0.8, ls='--', alpha=0.7)
    else:
        ax_I.set_xlabel(r'$q$ [$\mathrm{\AA}^{-1}$]', fontsize=FS_LBL)
    if title:
        ax_I.set_title(title, fontsize=FS_TTL)


def _valid(s: dict) -> np.ndarray:
    return (s['I'] > 0) & (s['sig'] > 0) & np.isfinite(s['I']) & np.isfinite(s['sig'])


def _colors(n: int) -> list:
    if n <= 10:
        return [plt.get_cmap('tab10')(i) for i in range(n)]
    return [plt.get_cmap('tab20')(i / max(n - 1, 1)) for i in range(n)]


def _safe(label: str) -> str:
    return re.sub(r'[^\w\-.]', '_', label)


# ── Data export helpers ────────────────────────────────────────────────────────

def save_dat(path: Path, q: np.ndarray, I: np.ndarray, sig: np.ndarray,
             label: str = '') -> None:
    """Write (q, I, σ) as whitespace-separated .dat, compatible with pripps --fit."""
    mask = np.isfinite(q) & np.isfinite(I) & np.isfinite(sig)
    q, I, sig = q[mask], I[mask], sig[mask]
    with open(path, 'w') as fh:
        if label:
            fh.write(f'# {label}\n')
        fh.write(f'{"q(A-1)":<24}{"I(q)":<24}{"Sigma_I":<24}\n')
        for qi, Ii, si in zip(q, I, sig):
            fh.write(f'{qi:24.10e}{Ii:24.10e}{si:24.10e}\n')


def make_data_dir(folder: Path, suffix: str = '', ts: str = '') -> Path:
    base = folder / f'processed_saxs{suffix}{ts}'
    base.mkdir(parents=True, exist_ok=True)
    return base


def _fit_ylim_to_xlim(ax, margin_decades: float = 0.12):
    """
    After ax.set_xlim() has been called, re-compute y limits from only the
    data points that fall within the current x window.  Works on log-y axes.
    """
    xlo, xhi = ax.get_xlim()
    ylo, yhi = np.inf, -np.inf
    for line in ax.get_lines():
        xd = np.asarray(line.get_xdata(), dtype=float)
        yd = np.asarray(line.get_ydata(), dtype=float)
        m = (xd >= xlo) & (xd <= xhi) & np.isfinite(yd) & (yd > 0)
        if m.any():
            ylo = min(ylo, float(yd[m].min()))
            yhi = max(yhi, float(yd[m].max()))
    if np.isfinite(ylo) and np.isfinite(yhi) and ylo < yhi:
        log_lo = np.log10(ylo) - margin_decades
        log_hi = np.log10(yhi) + margin_decades
        ax.set_ylim(10 ** log_lo, 10 ** log_hi)


def _zoom_mask(q: np.ndarray, I: np.ndarray,
               xlim: tuple | None, ylim: tuple | None) -> np.ndarray:
    """Boolean mask selecting points within the zoom axis limits."""
    mask = np.ones(len(q), dtype=bool)
    if xlim is not None:
        mask &= q >= xlim[0]
        if len(xlim) > 1 and xlim[1] is not None:
            mask &= q <= xlim[1]
    if ylim is not None:
        mask &= I >= ylim[0]
        if len(ylim) > 1 and ylim[1] is not None:
            mask &= I <= ylim[1]
    return mask


# ── Individual and overlay plots ───────────────────────────────────────────────

def plot_individual(s: dict, outdir: Path, datdir: Path | None = None):
    fig, ax_I, ax_snr = _make_Isnr_fig(6, 7)
    v = _valid(s)
    ax_I.plot(s['q'][v], s['I'][v], color='#1f77b4', lw=LW, label=s['label'])
    if ax_snr is not None:
        ax_snr.plot(s['q'][v], s['I'][v] / s['sig'][v], color='#1f77b4', lw=LW)
    _style_pair(ax_I, ax_snr, title=s['label'])
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / f'{_safe(s["name"])}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    if datdir is not None:
        save_dat(datdir / f'{_safe(s["name"])}.dat', s['q'], s['I'], s['sig'], s['label'])


def plot_overlay(samples: list, range_tag: str, outdir: Path,
                 datdir: Path | None = None):
    if not samples:
        return
    colors = _colors(len(samples))
    fig, ax_I, ax_snr = _make_Isnr_fig(7, 8)
    for s, c in zip(samples, colors):
        v = _valid(s)
        ax_I.plot(s['q'][v], s['I'][v], color=c, lw=LW, label=s['label'])
        if ax_snr is not None:
            ax_snr.plot(s['q'][v], s['I'][v] / s['sig'][v], color=c, lw=LW)
    _style_pair(ax_I, ax_snr, title=f'All samples — {range_tag}')
    ax_I.legend(fontsize=FS_LEG, frameon=True, loc='upper right')
    fig.tight_layout(pad=0.2)
    out = outdir / f'overlay_{range_tag}.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.relative_to(out.parents[3])}')
    if datdir is not None:
        for s in samples:
            save_dat(datdir / f'{_safe(s["name"])}.dat', s['q'], s['I'], s['sig'], s['label'])


# ── Sample grouping by identity across ranges ──────────────────────────────────

def _identity_key(s: dict) -> str:
    """Canonical key for matching across q-ranges: position + bare sample label."""
    pos  = s['sample']['position']
    lbl  = s['sample']['label']          # no rep suffix, no temperature
    return f'{pos}|{lbl}' if pos else lbl


def _display_identity(ser: dict) -> str:
    """Human-readable identity label (drop the position prefix for display)."""
    ik = ser['identity']
    return ik.split('|', 1)[1] if '|' in ik else ik


def group_by_identity(range_groups: dict[str, list]) -> list[dict]:
    """
    Build a list of series: each series is one physical sample with
    measurements at one or more q-ranges.

    Returns list of dicts:
        identity  : str
        ranges    : {range_label: list_of_samples}  (sorted lowest-q first)
    """
    all_identities: dict[str, dict[str, list]] = {}
    range_order = list(range_groups.keys())   # already sorted low-q first

    for rlabel, samples in range_groups.items():
        for s in samples:
            ik = _identity_key(s)
            if ik not in all_identities:
                all_identities[ik] = {r: [] for r in range_order}
            all_identities[ik][rlabel].append(s)

    series = []
    for ik, r_dict in all_identities.items():
        series.append(dict(identity=ik, ranges=r_dict))
    return series


# ── Overlap plots ──────────────────────────────────────────────────────────────

_LS_CYCLE = ['-', '--', ':', '-.']

def plot_overlap_overlay(series_list: list, range_order: list, outdir: Path,
                         datdir: Path | None = None):
    if not series_list:
        return

    # Assign one color per physical sample
    n_identities = len(series_list)
    colors        = _colors(n_identities)

    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)

    for ser, c in zip(series_list, colors):
        # Take first available replicate per range
        for i, rlabel in enumerate(range_order):
            slist = ser['ranges'].get(rlabel, [])
            if not slist:
                continue
            s  = slist[0]
            ls = _LS_CYCLE[i % len(_LS_CYCLE)]
            v  = _valid(s)
            ax_I.plot(s['q'][v], s['I'][v], color=c, lw=LW, ls=ls,
                      label=s['label'] if i == 0 else '')
            if ax_snr is not None:
                ax_snr.plot(s['q'][v], s['I'][v] / s['sig'][v], color=c, lw=LW, ls=ls)
            if datdir is not None:
                save_dat(datdir / f'{_safe(s["name"])}.dat',
                         s['q'], s['I'], s['sig'], s['label'])

    # Line-style legend for ranges
    style_handles = [
        Line2D([0], [0], color='gray', lw=LW, ls=_LS_CYCLE[i % len(_LS_CYCLE)],
               label=rlabel.replace('_', '-'))
        for i, rlabel in enumerate(range_order)
    ]
    _style_pair(ax_I, ax_snr, title='Overlap — all samples')
    l1 = ax_I.legend(fontsize=FS_LEG, frameon=True, loc='upper right')
    ax_I.legend(handles=style_handles, fontsize=FS_LEG,
                loc='lower left', frameon=True)
    ax_I.add_artist(l1)
    fig.tight_layout(pad=0.2)
    out = outdir / 'overlap_overlay.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.relative_to(out.parents[4])}')


def plot_overlap_individual(ser: dict, range_order: list, outdir: Path,
                            datdir: Path | None = None):
    fig, ax_I, ax_snr = _make_Isnr_fig(7, 8)
    for i, rlabel in enumerate(range_order):
        slist = ser['ranges'].get(rlabel, [])
        for s in slist:
            v  = _valid(s)
            ls = _LS_CYCLE[i % len(_LS_CYCLE)]
            ax_I.plot(s['q'][v], s['I'][v], lw=LW, ls=ls,
                      label=f'{s["label"]} ({rlabel.replace("_","-")})')
            if ax_snr is not None:
                ax_snr.plot(s['q'][v], s['I'][v] / s['sig'][v], lw=LW, ls=ls)
            if datdir is not None:
                save_dat(datdir / f'{_safe(s["name"])}.dat',
                         s['q'], s['I'], s['sig'], s['label'])
    disp = _display_identity(ser)
    _style_pair(ax_I, ax_snr, title=f'Overlap — {disp}')
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / f'{_safe(disp)}.png',
                dpi=DPI, bbox_inches='tight')
    plt.close(fig)


# ── Stitching ──────────────────────────────────────────────────────────────────

def _scale_factor(q_l, I_l, q_h, I_h, q_lo, q_hi) -> float:
    """Robust median log-ratio scale in the window [q_lo, q_hi]."""
    q_w = np.linspace(q_lo, q_hi, 200)
    fl  = interp1d(q_l, I_l, bounds_error=False, fill_value=np.nan)
    fh  = interp1d(q_h, I_h, bounds_error=False, fill_value=np.nan)
    Il  = fl(q_w)
    Ih  = fh(q_w)
    ok  = np.isfinite(Il) & np.isfinite(Ih) & (Il > 0) & (Ih > 0)
    if ok.sum() < 3:
        return 1.0
    return float(np.exp(np.median(np.log(Il[ok] / Ih[ok]))))


def estimate_detector_scale(lo: dict, hi: dict) -> float:
    """
    Estimate A_low/A_high for one sample using the high-q 40 % of the overlap.

    Using only the high-q end of the overlap avoids the beam-stop artefact at
    the low-q edge of the high-q detector (where Ih >> Il).
    """
    vl = (lo['I'] > 0) & np.isfinite(lo['I'])
    vh = (hi['I'] > 0) & np.isfinite(hi['I'])
    q_l, I_l = lo['q'][vl], lo['I'][vl]
    q_h, I_h = hi['q'][vh], hi['I'][vh]
    q_ov_lo = max(q_l.min(), q_h.min())
    q_ov_hi = min(q_l.max(), q_h.max())
    if q_ov_lo >= q_ov_hi:
        return 1.0
    hq_start = np.exp(np.log(q_ov_lo) + 0.60 * (np.log(q_ov_hi) - np.log(q_ov_lo)))
    return _scale_factor(q_l, I_l, q_h, I_h, hq_start, q_ov_hi)


def find_stitch_point(lo: dict, hi: dict) -> tuple[float, float]:
    """
    Find the optimal stitch point in the overlap region.

    Algorithm
    ---------
    1. Compute overlap [q_ov_lo, q_ov_hi] and interpolate both branches onto
       a common log-spaced grid.
    2. Compute a *provisional* scale factor from the high-q 40 % of the overlap
       (top in log-q space).  The low-q edge of the high-q detector carries a
       beam-stop artefact (Ih >> Il) that biases a full-overlap median; the
       high-q portion is free of that contamination.
    3. Restrict the cut search to the central 60 % of the overlap in log-q
       space to avoid both the beam-stop edge and the low-q noise floor.
    4. Within the search window score every candidate q* by
           amplitude mismatch : |log(I_lo / I_hi_prov)|
         + derivative mismatch : 0.5 * |d(lnI)/d(lnq)_lo - …_hi| / (|slope_lo| + ε)
       and take the minimum as q_cut.
    5. Recompute the *final* scale from a local window (~10 % of overlap)
       centred on q_cut, guaranteeing continuity at the stitch point.

    References: Glatter & Kratky (1982); BioXTAS RAW (Hopkins et al. 2017).
    """
    q_l = lo['q'][(lo['I'] > 0) & np.isfinite(lo['I'])]
    I_l = lo['I'][(lo['I'] > 0) & np.isfinite(lo['I'])]
    q_h = hi['q'][(hi['I'] > 0) & np.isfinite(hi['I'])]
    I_h = hi['I'][(hi['I'] > 0) & np.isfinite(hi['I'])]

    q_ov_lo = max(q_l.min(), q_h.min())
    q_ov_hi = min(q_l.max(), q_h.max())

    if q_ov_lo >= q_ov_hi:
        mid   = (q_l.max() + q_h.min()) / 2.0
        scale = _scale_factor(q_l, I_l, q_h, I_h,
                               q_l.max() * 0.9, q_l.max() * 1.0)
        return float(mid), float(scale)

    q_grid = np.logspace(np.log10(q_ov_lo * 1.02),
                          np.log10(q_ov_hi * 0.98), 300)
    fl  = interp1d(q_l, I_l, bounds_error=False, fill_value=np.nan)
    fh  = interp1d(q_h, I_h, bounds_error=False, fill_value=np.nan)
    Il  = fl(q_grid)
    Ih  = fh(q_grid)
    ok  = np.isfinite(Il) & np.isfinite(Ih) & (Il > 0) & (Ih > 0)

    if ok.sum() < 10:
        scale = _scale_factor(q_l, I_l, q_h, I_h, q_ov_lo, q_ov_hi)
        return float((q_ov_lo + q_ov_hi) / 2), float(scale)

    q_ov  = q_grid[ok]
    Il_ov = Il[ok]
    Ih_ov = Ih[ok]

    # Restrict cut search to central 60 % of the overlap in log-q space.
    log_q   = np.log(q_ov)
    lq_lo   = log_q[0]  + 0.20 * (log_q[-1] - log_q[0])
    lq_hi   = log_q[-1] - 0.20 * (log_q[-1] - log_q[0])
    search  = (log_q >= lq_lo) & (log_q <= lq_hi)

    if search.sum() < 5:
        search = np.ones(len(q_ov), dtype=bool)   # fallback: use full overlap

    # Provisional scale from the high-q 40 % of the overlap.  The low-q edge
    # of the high-q detector often carries a beam-stop artefact (Ih >> Il),
    # which biases a full-overlap median and produces the wrong scale.  Using
    # only the upper part of the overlap avoids that contaminated region.
    hq_start  = log_q[0] + 0.60 * (log_q[-1] - log_q[0])
    hq_mask   = log_q >= hq_start
    if hq_mask.sum() >= 5:
        scale_prov = float(np.exp(np.median(np.log(Il_ov[hq_mask] / Ih_ov[hq_mask]))))
    else:
        scale_prov = float(np.exp(np.median(np.log(Il_ov / Ih_ov))))
    Ih_prov = Ih_ov * scale_prov

    dq  = float(np.mean(np.diff(log_q))) if len(log_q) > 1 else 1.0
    win = max(5, (search.sum() // 6) | 1)
    win = min(win, len(q_ov) - 2)
    win = win if win % 2 == 1 else win - 1
    win = max(win, 5)

    try:
        dIl = savgol_filter(np.log(Il_ov),   win, 2, deriv=1, delta=dq)
        dIh = savgol_filter(np.log(Ih_prov), win, 2, deriv=1, delta=dq)
    except Exception:
        dIl = np.gradient(np.log(Il_ov),   log_q)
        dIh = np.gradient(np.log(Ih_prov), log_q)

    score = (np.abs(np.log(Il_ov / Ih_prov))
             + 0.5 * np.abs(dIl - dIh) / (np.abs(dIl) + 1e-6))
    score_masked = np.where(search, score, np.inf)
    i_cut = int(np.argmin(score_masked))
    q_cut = float(q_ov[i_cut])

    # Final scale from a local window around q_cut — guarantees continuity at
    # the stitch point regardless of what the two branches do elsewhere.
    hw    = max(5, len(q_ov) // 10)
    sl    = slice(max(0, i_cut - hw), min(len(q_ov), i_cut + hw + 1))
    ratio = Il_ov[sl] / Ih_ov[sl]
    valid = ratio[np.isfinite(ratio) & (ratio > 0)]
    scale = float(np.exp(np.median(np.log(valid)))) if len(valid) >= 3 \
            else scale_prov

    return q_cut, scale


def _stitch_pair(q_l, I_l, sig_l, q_h, I_h, sig_h,
                 qcut: float | None, norm_exp: float = 1.0) -> tuple:
    """
    Stitch two (q, I, sig) arrays.  Returns (q, I, sig, qcut_used, scale).
    The high-q branch is scaled to match the low-q branch.
    """
    # Build temporary dicts for find_stitch_point
    lo = dict(q=q_l, I=I_l, sig=sig_l)
    hi = dict(q=q_h, I=I_h, sig=sig_h)

    if qcut is None:
        qcut, scale = find_stitch_point(lo, hi)
    else:
        vl = (I_l > 0) & np.isfinite(I_l)
        vh = (I_h > 0) & np.isfinite(I_h)
        q_ov_lo = max(q_l[vl].min(), q_h[vh].min())
        q_ov_hi = min(q_l[vl].max(), q_h[vh].max())
        scale   = _scale_factor(
            q_l[vl], I_l[vl], q_h[vh], I_h[vh],
            max(q_ov_lo, qcut * 0.7),
            min(q_ov_hi, qcut * 1.3))

    I_h_sc   = I_h   * scale
    sig_h_sc = sig_h * scale

    vl = (I_l > 0) & np.isfinite(I_l)
    vh = (I_h > 0) & np.isfinite(I_h)

    use_l = vl & (q_l <  qcut)
    use_h = vh & (q_h >= qcut)

    q_m   = np.concatenate([q_l[use_l],   q_h[use_h]])
    I_m   = np.concatenate([I_l[use_l],   I_h_sc[use_h]])
    sig_m = np.concatenate([sig_l[use_l], sig_h_sc[use_h]])
    return q_m, I_m, sig_m, qcut, scale


def merge_weighted(q_l, I_l, sig_l, q_h, I_h, sig_h,
                   alpha: float) -> tuple:
    """
    Merge two q-ranges using a global detector cross-calibration factor alpha.

    alpha = A_low / A_high is applied to the high-q branch to bring it onto the
    same absolute scale as the low-q branch.  In the overlap region the two
    branches are combined by a variance-weighted average; outside the overlap
    each branch contributes exclusively.  No per-sample scale factor is applied,
    so inter-sample calibration is preserved.

    Returns (q, I, sig, q_overlap_mid, alpha).
    """
    I_h_sc   = I_h   * alpha
    sig_h_sc = sig_h * alpha

    vl = (I_l > 0) & np.isfinite(I_l) & (sig_l > 0)
    vh = (I_h_sc > 0) & np.isfinite(I_h_sc) & (sig_h_sc > 0)
    ql, Il, sl = q_l[vl], I_l[vl], sig_l[vl]
    qh, Ih, sh = q_h[vh], I_h_sc[vh], sig_h_sc[vh]

    q_ov_lo = max(ql.min(), qh.min())
    q_ov_hi = min(ql.max(), qh.max())

    if q_ov_lo >= q_ov_hi:
        # No overlap — concatenate directly
        idx   = np.argsort(np.concatenate([ql, qh]))
        q_mid = float((ql.max() + qh.min()) / 2.0)
        return (np.concatenate([ql, qh])[idx],
                np.concatenate([Il, Ih])[idx],
                np.concatenate([sl, sh])[idx],
                q_mid, alpha)

    # Three regions: pre-overlap (low only), overlap (weighted avg), post-overlap (high only)
    pre_l  = ql < q_ov_lo
    post_h = qh > q_ov_hi
    in_ov  = (ql >= q_ov_lo) & (ql <= q_ov_hi)   # use low-q grid in overlap

    q_ov  = ql[in_ov]
    Il_ov = Il[in_ov]
    sl_ov = sl[in_ov]

    fi    = interp1d(qh, Ih, kind='linear', bounds_error=False, fill_value=np.nan)
    fs    = interp1d(qh, sh, kind='linear', bounds_error=False, fill_value=np.nan)
    Ih_ov = fi(q_ov)
    sh_ov = fs(q_ov)

    valid_h = np.isfinite(Ih_ov) & (sh_ov > 0)
    w_l   = 1.0 / sl_ov**2
    w_h   = np.where(valid_h, 1.0 / sh_ov**2, 0.0)
    w_tot = w_l + w_h
    I_ov  = (w_l * Il_ov + np.where(valid_h, w_h * Ih_ov, 0.0)) / w_tot
    s_ov  = 1.0 / np.sqrt(w_tot)

    q_m   = np.concatenate([ql[pre_l],  q_ov,  qh[post_h]])
    I_m   = np.concatenate([Il[pre_l],  I_ov,  Ih[post_h]])
    sig_m = np.concatenate([sl[pre_l],  s_ov,  sh[post_h]])

    return q_m, I_m, sig_m, float((q_ov_lo + q_ov_hi) / 2.0), alpha


def stitch_chain(ordered_samples: list,
                 qcut: float | None = None,
                 normalize_exposure: bool = False,
                 alpha: float | None = None) -> tuple:
    """
    Chain-stitch an ordered list of samples from lowest-q to highest-q.

    If alpha is provided (global detector cross-calibration), uses
    merge_weighted for a smooth, scale-preserving merge.  Otherwise falls back
    to the per-sample hard-cut approach (find_stitch_point).

    Returns (q_merged, I_merged, sig_merged, list_of_(q_junction, scale) per join).
    """
    if len(ordered_samples) < 2:
        s = ordered_samples[0]
        v = _valid(s)
        return s['q'][v], s['I'][v], s['sig'][v], []

    def _arrays(s):
        exp = s['exposure'] if normalize_exposure else 1.0
        v   = _valid(s)
        return s['q'][v], s['I'][v] / exp, s['sig'][v] / exp

    q_acc, I_acc, sig_acc = _arrays(ordered_samples[0])
    joins = []

    for s in ordered_samples[1:]:
        q_h, I_h, sig_h = _arrays(s)
        if alpha is not None:
            q_acc, I_acc, sig_acc, qc, sc = merge_weighted(
                q_acc, I_acc, sig_acc, q_h, I_h, sig_h, alpha)
        else:
            q_acc, I_acc, sig_acc, qc, sc = _stitch_pair(
                q_acc, I_acc, sig_acc, q_h, I_h, sig_h, qcut)
        joins.append((qc, sc))

    return q_acc, I_acc, sig_acc, joins


# ── Stitched plots ─────────────────────────────────────────────────────────────

def _plot_stitched_overlay_core(results: list, ax_I, ax_snr):
    """Shared drawing logic for all stitched overlay variants."""
    colors = _colors(len(results))
    for item, c in zip(results, colors):
        q, I, sig, joins, lbl = item[0], item[1], item[2], item[3], item[4]
        v = (I > 0) & np.isfinite(I) & (sig > 0)
        ax_I.plot(q[v], I[v], color=c, lw=LW, label=lbl)
        if ax_snr is not None:
            ax_snr.plot(q[v], I[v]/sig[v], color=c, lw=LW)
        for qc, _ in joins:
            ax_I.axvline(qc, color=c, lw=0.6, ls=':', alpha=0.5)


def plot_stitched_overlay(results: list, outdir: Path,
                          datdir: Path | None = None):
    """results: list of (q, I, sig, joins, label, identity, temperature)."""
    if not results:
        return
    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)
    _plot_stitched_overlay_core(results, ax_I, ax_snr)
    _style_pair(ax_I, ax_snr, title='Stitched — all samples')
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / 'stitched_overlay.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.relative_to(out.parents[4])}')
    if datdir is not None:
        for q, I, sig, _joins, lbl, *_ in results:
            save_dat(datdir / f'{_safe(lbl)}.dat', q, I, sig, lbl)


_ZOOM_XLIM = (1e-2, None)
_ZOOM_YLIM = (1e-5, 1e-2)


def plot_stitched_overlay_zoom(results: list, outdir: Path,
                                datdir: Path | None = None):
    """Like plot_stitched_overlay but zoomed to q > 1e-2 and I(q) < 1e-2, bottom 1e-5."""
    if not results:
        return
    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)
    _plot_stitched_overlay_core(results, ax_I, ax_snr)
    _style_pair(ax_I, ax_snr, title='Stitched — high-q zoom')
    ax_I.set_xlim(left=_ZOOM_XLIM[0])
    ax_I.set_ylim(bottom=_ZOOM_YLIM[0], top=_ZOOM_YLIM[1])
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / 'stitched_overlay_zoom.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.relative_to(out.parents[4])}')
    if datdir is not None:
        for q, I, sig, _joins, lbl, *_ in results:
            m = _zoom_mask(q, I, _GRP_XLIM, _GRP_YLIM)
            save_dat(datdir / f'{_safe(lbl)}.dat', q[m], I[m], sig[m], lbl)


def _save_grouped_overlay(relabelled: list, title: str, stem: str, outdir: Path,
                           xlim=None, ylim=None, datdir: Path | None = None,
                           ylabel_I=r'$I(q)$ [a.u.]'):
    """Draw one grouped overlay and save; optionally zoom with fixed axis limits."""
    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)
    _plot_stitched_overlay_core(relabelled, ax_I, ax_snr)
    _style_pair(ax_I, ax_snr, title=title, ylabel_I=ylabel_I)
    if xlim is not None:
        ax_I.set_xlim(*xlim)
        if ax_snr is not None:
            ax_snr.set_xlim(*xlim)
    if ylim is not None:
        ax_I.set_ylim(*ylim)
    elif xlim is not None:
        _fit_ylim_to_xlim(ax_I)
        ax_I.set_ylim(top=1e-3)
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / f'{stem}.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.name}')
    if datdir is not None:
        for q, I, sig, _joins, lbl, *_ in relabelled:
            m = _zoom_mask(q, I, xlim, ylim) if (xlim or ylim) else slice(None)
            save_dat(datdir / f'{_safe(lbl)}.dat', q[m], I[m], sig[m], lbl)


_GRP_XLIM = (8e-2, 7e-1)
_GRP_YLIM = (1e-5, 1e-2)


def plot_stitched_by_temperature(results: list, outdir: Path,
                                  datdir: Path | None = None):
    """One overlay per temperature (full range + zoom) — curves labelled by sample identity."""
    by_temp: dict[str, list] = {}
    for item in results:
        by_temp.setdefault(item[6], []).append(item)
    if len(by_temp) < 2:
        return
    bt_dir      = ensure(outdir / 'by_temperature')
    bt_zoom_dir = ensure(outdir / 'by_temperature_zoom')
    for t, items in sorted(by_temp.items()):
        relabelled = [(q, I, s, j, ident, ident, tt)
                      for (q, I, s, j, _lbl, ident, tt, *_) in items]
        d      = ensure(datdir / 'by_temperature')      if datdir is not None else None
        d_zoom = ensure(datdir / 'by_temperature_zoom') if datdir is not None else None
        _save_grouped_overlay(relabelled, f'Stitched — {t}', _safe(t), bt_dir, datdir=d)
        _save_grouped_overlay(relabelled, f'Stitched — {t} (zoom)',
                              _safe(t), bt_zoom_dir,
                              xlim=_GRP_XLIM, ylim=_GRP_YLIM, datdir=d_zoom)


def plot_stitched_by_sample(results: list, outdir: Path,
                             datdir: Path | None = None):
    """One overlay per sample identity (full range + zoom) — curves labelled by temperature."""
    by_ident: dict[str, list] = {}
    for item in results:
        by_ident.setdefault(item[5], []).append(item)
    if len(by_ident) < 2:
        return
    bs_dir      = ensure(outdir / 'by_sample')
    bs_zoom_dir = ensure(outdir / 'by_sample_zoom')
    for ident, items in sorted(by_ident.items()):
        relabelled = [(q, I, s, j, tt, ident, tt)
                      for (q, I, s, j, _lbl, ident, tt, *_) in items]
        d      = ensure(datdir / 'by_sample')      if datdir is not None else None
        d_zoom = ensure(datdir / 'by_sample_zoom') if datdir is not None else None
        _save_grouped_overlay(relabelled, f'Stitched — {ident}', _safe(ident), bs_dir, datdir=d)
        _save_grouped_overlay(relabelled, f'Stitched — {ident} (zoom)',
                              _safe(ident), bs_zoom_dir,
                              xlim=_GRP_XLIM, ylim=_GRP_YLIM, datdir=d_zoom)


_NORM_YLABEL = r'$I(q)\,/\,c$ [a.u.·mL/mg]'


def plot_conc_norm_suite(results: list, outdir: Path,
                          datdir: Path | None = None):
    """
    Full suite of concentration-normalised I(q)/c overlay plots, mirroring
    the stitched overlay architecture:

      outdir/stitched_conc_norm.png          — all TC samples overlaid
      outdir/stitched_conc_norm_zoom.png     — same, q/I zoom window
      outdir/by_temperature_norm/            — one plot per temperature
      outdir/by_temperature_norm_zoom/
      outdir/by_sample_norm/                 — one plot per sample identity
      outdir/by_sample_norm_zoom/
    """
    tc = [(q, I, sig, joins, lbl, ident, t, c)
          for q, I, sig, joins, lbl, ident, t, c in results
          if c is not None and c > 0]
    if not tc:
        return

    # Pre-normalise I and sig by concentration
    norm = [(q, I / c, sig / c, joins, lbl, ident, t, c)
            for q, I, sig, joins, lbl, ident, t, c in tc]

    # Shared zoom y limits — computed once from ALL norm data within xlim so
    # every zoom plot in this folder uses identical axes for direct comparison.
    xlo, xhi = _GRP_XLIM
    _ylo = np.inf
    for q, I_n, *_ in norm:
        m = (q >= xlo) & (q <= xhi) & (I_n > 0) & np.isfinite(I_n)
        if m.any():
            _ylo = min(_ylo, float(I_n[m].min()))
    if np.isfinite(_ylo):
        _zoom_ylo = 10 ** (np.log10(_ylo) - 0.15)
    else:
        _zoom_ylo = 1e-7
    zoom_ylim = (_zoom_ylo, 1e-3)

    # 1. All-samples overlay
    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)
    _plot_stitched_overlay_core(norm, ax_I, ax_snr)
    _style_pair(ax_I, ax_snr, title='Stitched I(q)/c — all samples',
                ylabel_I=_NORM_YLABEL)
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / 'stitched_conc_norm.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.name}')

    # 2. Zoom overlay
    fig, ax_I, ax_snr = _make_Isnr_fig(8, 9)
    _plot_stitched_overlay_core(norm, ax_I, ax_snr)
    _style_pair(ax_I, ax_snr, title='Stitched I(q)/c — zoom',
                ylabel_I=_NORM_YLABEL)
    ax_I.set_xlim(*_GRP_XLIM)
    ax_I.set_ylim(*zoom_ylim)
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / 'stitched_conc_norm_zoom.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.name}')

    # 3 & 4. By temperature (full + zoom)
    by_temp: dict[str, list] = {}
    for item in norm:
        by_temp.setdefault(item[6], []).append(item)
    if len(by_temp) >= 2:
        bt_dir      = ensure(outdir / 'by_temperature_norm')
        bt_zoom_dir = ensure(outdir / 'by_temperature_norm_zoom')
        for t, items in sorted(by_temp.items()):
            relabelled = [(q, I, s, j, ident, ident, tt)
                          for (q, I, s, j, _lbl, ident, tt, *_) in items]
            _save_grouped_overlay(relabelled, f'I(q)/c — {t}',
                                  _safe(t), bt_dir, ylabel_I=_NORM_YLABEL)
            _save_grouped_overlay(relabelled, f'I(q)/c — {t} (zoom)',
                                  _safe(t), bt_zoom_dir,
                                  xlim=_GRP_XLIM, ylim=zoom_ylim,
                                  ylabel_I=_NORM_YLABEL)

    # 5 & 6. By sample (full + zoom)
    by_ident: dict[str, list] = {}
    for item in norm:
        by_ident.setdefault(item[5], []).append(item)
    if len(by_ident) >= 2:
        bs_dir      = ensure(outdir / 'by_sample_norm')
        bs_zoom_dir = ensure(outdir / 'by_sample_norm_zoom')
        for ident, items in sorted(by_ident.items()):
            relabelled = [(q, I, s, j, tt, ident, tt)
                          for (q, I, s, j, _lbl, ident, tt, *_) in items]
            _save_grouped_overlay(relabelled, f'I(q)/c — {ident}',
                                  _safe(ident), bs_dir, ylabel_I=_NORM_YLABEL)
            _save_grouped_overlay(relabelled, f'I(q)/c — {ident} (zoom)',
                                  _safe(ident), bs_zoom_dir,
                                  xlim=_GRP_XLIM, ylim=zoom_ylim,
                                  ylabel_I=_NORM_YLABEL)

    # Save normalised .dat files
    if datdir is not None:
        norm_dat = ensure(datdir / 'conc_norm')
        for q, I, sig, _joins, lbl, _ident, _t, c in tc:
            save_dat(norm_dat / f'{_safe(lbl)}_norm.dat', q, I / c, sig / c,
                     f'{lbl} / {c:.4g} mg/mL')


def plot_stitched_individual(q_m, I_m, sig_m, joins,
                              ordered_samples: list, range_order: list,
                              outdir: Path, title: str,
                              datdir: Path | None = None):
    fig, ax_I, ax_snr = _make_Isnr_fig(7, 8)

    # Original branches (faded) — one curve per range in this temperature group
    for i, s in enumerate(ordered_samples):
        rlabel = s['qrange']
        ls = _LS_CYCLE[i % len(_LS_CYCLE)]
        v  = _valid(s)
        ax_I.plot(s['q'][v], s['I'][v], color='gray',
                  lw=0.8, ls=ls, alpha=0.45,
                  label=f'orig {rlabel.replace("_","-")}')

    # Stitched
    v = (I_m > 0) & np.isfinite(I_m) & (sig_m > 0)
    ax_I.plot(q_m[v], I_m[v], color='#1f77b4', lw=LW, label='stitched')
    if ax_snr is not None:
        ax_snr.plot(q_m[v], I_m[v]/sig_m[v], color='#1f77b4', lw=LW)

    # Stitch points
    cut_colors = ['#d62728', '#ff7f0e', '#2ca02c', '#9467bd']
    for k, (qc, sc) in enumerate(joins):
        cc = cut_colors[k % len(cut_colors)]
        ax_I.axvline(qc, color=cc, lw=0.8, ls='--',
                     label=f'$q_{{cut,{k+1}}}$ = {qc:.4f} Å⁻¹')
        if ax_snr is not None:
            ax_snr.axvline(qc, color=cc, lw=0.8, ls='--')

    _style_pair(ax_I, ax_snr, title=f'Stitched — {title}')
    ax_I.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(outdir / f'{_safe(title)}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    if datdir is not None:
        save_dat(datdir / f'{_safe(title)}.dat', q_m, I_m, sig_m, title)


# ── S(q) calculation ──────────────────────────────────────────────────────────

def load_pq_fit(pq_dir: Path, temp_str: str,
                comb: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load a fitted form-factor curve from a fit_result CSV in pq_dir.

    Filename convention: fit_result_{T}.csv or fit_result_comb_{T}.csv
    where T is the integer temperature parsed from temp_str (e.g. '25°C' → 25).

    Returns (q, i_fit) arrays, or None if the file is not found.
    """
    m = re.match(r'(\d+)', temp_str)
    if not m:
        return None
    T = m.group(1)
    stem = f'fit_result_comb_{T}' if comb else f'fit_result_{T}'
    path = pq_dir / f'{stem}.csv'
    if not path.exists():
        return None
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    q_pq  = data[:, 0]
    i_fit = data[:, 2]          # column: i_fit
    ok    = (i_fit > 0) & np.isfinite(i_fit)
    return q_pq[ok], i_fit[ok]


def compute_sq(q_t, I_t, sig_t, q_r, I_r, sig_r, c_t, c_r):
    """S(q) = I(q,c) / [(c/c0)*I(q,c0)] with propagated uncertainty."""
    fi  = interp1d(q_r, I_r,   kind='linear', bounds_error=False, fill_value=np.nan)
    fs  = interp1d(q_r, sig_r, kind='linear', bounds_error=False, fill_value=np.nan)
    Ir  = fi(q_t)
    sr  = fs(q_t)
    P   = (c_t / c_r) * Ir
    ok  = (I_t > 0) & (Ir > 0) & np.isfinite(I_t) & np.isfinite(Ir)
    S   = I_t[ok] / P[ok]
    sigS = S * np.sqrt((sig_t[ok] / I_t[ok])**2 + (sr[ok] / Ir[ok])**2)
    return q_t[ok], S, sigS


def compute_sq_pq(q_t, I_t, sig_t, q_pq, I_pq, c_t, c_ref,
                  norm_qlo: float = 0.25, norm_qhi: float = 0.40):
    """
    Seff(q) using a smooth fitted form factor P(q) as denominator.

    I_pq is assumed to be already on the scale of c_ref mg/mL experimental data
    (i.e. it is the i_fit column from a form-factor CSV fitted to that sample).

    Steps:
      1. raw_S(q) = I_t(q) / [(c_t/c_ref) * I_pq(q)]
      2. norm_factor = mean(raw_S for q in [norm_qlo, norm_qhi])
         where S(q) -> 1 and the form factor fit is still valid.
      3. Seff = raw_S / norm_factor

    Error: propagated from I_t only (I_pq is noise-free model).
    Returns (q, Seff, sigma_Seff).
    """
    fi   = interp1d(q_pq, I_pq, kind='linear', bounds_error=False, fill_value=np.nan)
    P    = (c_t / c_ref) * fi(q_t)
    ok   = (I_t > 0) & (P > 0) & np.isfinite(I_t) & np.isfinite(P)
    q_v  = q_t[ok]
    rawS = I_t[ok] / P[ok]
    sigS = (sig_t[ok] / I_t[ok]) * rawS

    norm_m = (q_v >= norm_qlo) & (q_v <= norm_qhi)
    if norm_m.sum() >= 3:
        nf   = float(np.mean(rawS[norm_m]))
        Seff = rawS / nf
        sigS = sigS / nf
    else:
        Seff = rawS
        print(f'    [WARN] compute_sq_pq: fewer than 3 points in norm window '
              f'[{norm_qlo}, {norm_qhi}]; skipping normalization.')
    return q_v, Seff, sigS


def plot_sq_by_temperature(sq_results: list, outdir: Path,
                            datdir: Path | None = None):
    """One S(q) overlay per temperature. sq_results: list of (q,S,sig,conc_mg,temp)."""
    by_temp: dict[str, list] = {}
    for item in sq_results:
        by_temp.setdefault(item[4], []).append(item)
    for t, items in sorted(by_temp.items()):
        colors = _colors(len(items))
        fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)
        for (q, S, sig, c, _t), col in zip(items, colors):
            v = (S > 0) & np.isfinite(S)
            ax.plot(q[v], S[v], color=col, lw=LW, label=f'TC {c:g} mg/mL')
        ax.set_xscale('log')
        ax.set_xlabel(r'$q$ [$\mathrm{\AA}^{-1}$]', fontsize=FS_LBL)
        ax.set_ylabel(r'$S(q)$', fontsize=FS_LBL)
        ax.set_title(f'S(q) — {t}', fontsize=FS_TTL)
        ax.grid(True, alpha=A_GRID)
        ax.tick_params(labelsize=FS_TK)
        ax.legend(fontsize=FS_LEG, frameon=True)
        fig.tight_layout(pad=0.2)
        out = outdir / f'Sq_{_safe(t)}.png'
        fig.savefig(out, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        print(f'    {out.name}')
        if datdir is not None:
            for q, S, sig, c, temp in items:
                lbl = f'TC {c:g} mg_mL, {temp}'
                save_dat(datdir / f'{_safe(lbl)}.dat', q, S, sig, lbl)


def plot_sq_by_concentration(sq_results: list, outdir: Path):
    """One S(q) overlay per concentration. sq_results: list of (q,S,sig,conc_mg,temp)."""
    by_conc: dict[float, list] = {}
    for item in sq_results:
        by_conc.setdefault(item[3], []).append(item)
    for c, items in sorted(by_conc.items()):
        colors = _colors(len(items))
        fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)
        for (q, S, sig, _c, t), col in zip(items, colors):
            v = (S > 0) & np.isfinite(S)
            ax.plot(q[v], S[v], color=col, lw=LW, label=t)
        ax.set_xscale('log')
        ax.set_xlabel(r'$q$ [$\mathrm{\AA}^{-1}$]', fontsize=FS_LBL)
        ax.set_ylabel(r'$S(q)$', fontsize=FS_LBL)
        ax.set_title(f'S(q) — TC {c:g} mg/mL', fontsize=FS_TTL)
        ax.grid(True, alpha=A_GRID)
        ax.tick_params(labelsize=FS_TK)
        ax.legend(fontsize=FS_LEG, frameon=True)
        fig.tight_layout(pad=0.2)
        out = outdir / f'Sq_TC_{_safe(f"{c:g}_mg_mL")}.png'
        fig.savefig(out, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        print(f'    {out.name}')


# ── Guinier analysis and B2 from I(q) ────────────────────────────────────────

def _guinier_fail(n: int = 0) -> dict:
    return dict(I0=np.nan, I0_err=np.nan, Rg=np.nan, Rg_err=np.nan,
                qRg_max=np.nan, q_lo=np.nan, q_hi=np.nan, n_pts=n, valid=False,
                q_lo_masked=None)


def guinier_fit(q: np.ndarray, I: np.ndarray, sigI: np.ndarray,
                q_max: float = 0.25,
                snr_min: float = 2.0) -> dict:
    """
    Weighted Guinier fit: ln I(q) = ln I(0) − Rg²q²/3.

    SNR cut (I/σ ≥ snr_min) and 3-MAD sigma-clip on ln I remove noisy/artefact
    points.  After an initial fit the range is trimmed to q·Rg < 1.3 and the
    fit is repeated if needed.  A second auto-detection pass identifies
    consecutive low-q points that deviate upward from the fitted line (aggregation
    artefacts), excludes them, and refits.  Masked points are stored in
    q_lo_masked for grey-shadow display in _plot_guinier.

    Returns dict: I0, I0_err, Rg [Å], Rg_err, qRg_max, q_lo, q_hi, n_pts,
                  valid, q_lo_masked.
    """
    def _do_fit(q_w, I_w, sig_w):
        lnI = np.log(I_w)
        med = np.median(lnI)
        mad = np.median(np.abs(lnI - med)) * 1.4826
        if mad > 0:
            ok = np.abs(lnI - med) <= 3.0 * mad
            if ok.sum() >= 3:
                q_w, I_w, sig_w, lnI = q_w[ok], I_w[ok], sig_w[ok], lnI[ok]
        if len(q_w) < 3:
            return None
        w = I_w / sig_w
        try:
            cf, cov = np.polyfit(q_w ** 2, lnI, 1, w=w, cov=True)
        except (np.linalg.LinAlgError, ValueError):
            return None
        slope, intercept = float(cf[0]), float(cf[1])
        if slope >= 0:
            return None
        Rg     = float(np.sqrt(-3.0 * slope))
        Rg_err = float(1.5 * float(np.sqrt(cov[0, 0])) / Rg)
        I0     = float(np.exp(intercept))
        I0_err = float(I0 * float(np.sqrt(cov[1, 1])))
        return dict(I0=I0, I0_err=I0_err, Rg=Rg, Rg_err=Rg_err,
                    qRg_max=float(q_w.max() * Rg),
                    q_lo=float(q_w.min()), q_hi=float(q_w.max()),
                    n_pts=len(q_w), valid=True)

    def _fit_trimmed(mask_in):
        """Fit + auto-trim to q·Rg < 1.3; returns None on failure."""
        q_w, I_w, sig_w = q[mask_in], I[mask_in], sigI[mask_in]
        if len(q_w) < 3:
            return None
        r = _do_fit(q_w, I_w, sig_w)
        if r is None:
            return None
        q_valid = 1.3 / r['Rg']
        if r['q_hi'] > q_valid:
            m2 = mask_in & (q <= q_valid)
            if m2.sum() >= 3:
                r2 = _do_fit(q[m2], I[m2], sigI[m2])
                if r2 is not None:
                    return r2
        return r

    mask = ((q <= q_max) & (I > 0) &
            np.isfinite(I) & np.isfinite(sigI) & (sigI > 0))
    if snr_min > 0:
        mask &= (I / sigI) >= snr_min

    if mask.sum() < 3:
        return _guinier_fail(int(mask.sum()))

    r = _fit_trimmed(mask)
    if r is None:
        return _guinier_fail(int(mask.sum()))

    # Auto-detect consecutive low-q aggregation artefacts: points at the low-q
    # end that lie above the fitted Guinier line by more than 1 std of residuals.
    sort_idx = np.argsort(q[mask])
    q_all = q[mask][sort_idx]
    I_all = I[mask][sort_idx]
    lnI_fit = np.log(r['I0']) - r['Rg'] ** 2 / 3.0 * q_all ** 2
    res = np.log(I_all) - lnI_fit
    fin = np.isfinite(res)
    res_std = float(np.std(res[fin])) if fin.sum() > 1 else 0.0

    q_lo_masked = None
    if res_std > 0:
        thresh = max(2.0 * res_std, 0.2)   # require clear upward deviation
        # Need ≥2 consecutive above-threshold points from low-q end
        run = 0
        q_run_max = None
        for qi, ri in zip(q_all, res):
            if np.isfinite(ri) and ri > thresh:
                run += 1
                q_run_max = float(qi)
            else:
                break
        if run >= 2:
            q_lo_masked = q_run_max

    if q_lo_masked is not None:
        mask_clean = mask & (q > q_lo_masked)
        if mask_clean.sum() >= 3:
            r_clean = _fit_trimmed(mask_clean)
            if r_clean is not None:
                r_clean['q_lo_masked'] = q_lo_masked
                return r_clean

    r['q_lo_masked'] = None
    return r


def _plot_guinier(tc_zoom: list, rows: list, outdir: Path) -> None:
    valid = [(tc_zoom[i], rows[i]) for i in range(len(rows)) if rows[i]['valid']]
    if not valid:
        return
    colors = _colors(len(valid))
    fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)
    for (q, I, sig, conc_mg, temp), r, c in zip(
            [s for s, _ in valid], [f for _, f in valid], colors):
        q_lm  = r.get('q_lo_masked')
        v_all = (I > 0) & np.isfinite(I) & np.isfinite(sig) & (q <= r['q_hi'] * 1.5)
        if q_lm is not None:
            v_grey = v_all & (q <= q_lm)
            v_col  = v_all & (q > q_lm)
        else:
            v_grey = np.zeros(len(q), dtype=bool)
            v_col  = v_all
        # Grey shadow for low-q masked points (aggregation artefacts)
        if v_grey.any():
            ax.scatter(q[v_grey] ** 2, np.log(I[v_grey]),
                       color='lightgray', s=14, zorder=1, alpha=0.65,
                       linewidths=0)
        # Coloured points used in fit
        ax.errorbar(q[v_col] ** 2, np.log(I[v_col]), yerr=sig[v_col] / I[v_col],
                    fmt='.', color=c, ms=3, lw=0.5, alpha=0.5,
                    label=f'TC {conc_mg:g} mg/mL, {temp}')
        q_line = np.linspace(0, r['q_hi'] ** 2 * 1.1, 100)
        ax.plot(q_line, np.log(r['I0']) - r['Rg'] ** 2 / 3.0 * q_line,
                color=c, lw=1.2, ls='--')
        ax.axvline((1.3 / r['Rg']) ** 2, color=c, lw=0.6, ls=':', alpha=0.4)
    ax.set_xlabel(r'$q^2$ [$\mathrm{\AA}^{-2}$]', fontsize=FS_LBL)
    ax.set_ylabel(r'$\ln\,I(q)$', fontsize=FS_LBL)
    ax.set_title('Guinier plot', fontsize=FS_TTL)
    ax.grid(True, alpha=A_GRID)
    ax.tick_params(labelsize=FS_TK)
    ax.legend(fontsize=FS_LEG, frameon=True, loc='upper right')
    fig.tight_layout(pad=0.2)
    out = outdir / 'guinier_plot.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.name}')


def _plot_zimm_iq(rows: list, outdir: Path) -> None:
    by_temp: dict[str, list] = {}
    for r in rows:
        if r['valid']:
            by_temp.setdefault(r['temp'], []).append(r)
    if not by_temp:
        return
    colors = _colors(len(by_temp))
    fig, ax = plt.subplots(figsize=(6, 5), dpi=DPI)
    for (t, pts), col in zip(sorted(by_temp.items()), colors):
        pts_s  = sorted(pts, key=lambda x: x['conc_mg'])
        c_g    = np.array([p['conc_mg'] / 1000.0 for p in pts_s])
        I0_arr = np.array([p['I0'] for p in pts_s])
        I0_err = np.array([p['I0_err'] for p in pts_s])
        y      = c_g / I0_arr
        y_err  = np.maximum(c_g * I0_err / I0_arr ** 2, 1e-30)
        ax.errorbar(c_g * 1000, y, yerr=y_err, fmt='o', color=col,
                    ms=5, lw=LW, label=t)
        if len(pts_s) >= 2:
            cf     = np.polyfit(c_g, y, 1, w=1.0 / y_err)
            c_line = np.linspace(0, c_g.max() * 1.15, 80)
            ax.plot(c_line * 1000, np.polyval(cf, c_line),
                    color=col, lw=0.8, ls='--', alpha=0.7)
    ax.set_xlabel(r'$c$ [mg/mL]', fontsize=FS_LBL)
    ax.set_ylabel(r'$c\,/\,I(0)$ [a.u.]', fontsize=FS_LBL)
    ax.set_title('Zimm plot', fontsize=FS_TTL)
    ax.grid(True, alpha=A_GRID)
    ax.tick_params(labelsize=FS_TK)
    ax.legend(fontsize=FS_LEG, frameon=True)
    fig.tight_layout(pad=0.2)
    out = outdir / 'zimm_plot.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'    {out.name}')


def analyse_guinier_b2(tc_zoom: list,
                       outdir: Path,
                       q_max: float = 0.25,
                       snr_min: float = 2.0) -> None:
    """
    Guinier analysis on each stitched I(q) curve in tc_zoom → Rg, I(0), B2.

    tc_zoom entries: (q, I, sig, conc_mg, temp).

    Per sample: fit ln I = ln I(0) − Rg²q²/3, auto-trimmed to q·Rg < 1.3.
    Zimm plot (c/I(0) vs c) per temperature gives B2 without absolute calibration:
        slope/intercept = 2·B2·M  →  B2 = slope / (2·M · intercept)   [mol·mL/g²]

    Saves guinier_b2.csv, Guinier plot, and Zimm plot in outdir.
    """
    if not tc_zoom:
        return

    rows: list[dict] = []
    for q, I, sig, conc_mg, temp in tc_zoom:
        r = guinier_fit(q, I, sig, q_max=q_max, snr_min=snr_min)
        rows.append(dict(temp=temp, conc_mg=conc_mg, **r))

    print(f'\n  Guinier analysis  (initial q_max = {q_max} Å⁻¹, SNR ≥ {snr_min}):')
    hdr = (f'  {"c [mg/mL]":<12} {"Temp":<8} {"Rg [Å]":<10} {"±":<7} '
           f'{"I(0)":<12} {"q·Rg_max":<10} n')
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))
    for r in rows:
        rg_s = f'{r["Rg"]:.2f}'      if r['valid'] else '—'
        re_s = f'{r["Rg_err"]:.2f}'  if r['valid'] else ''
        i0_s = f'{r["I0"]:.4e}'      if r['valid'] else '—'
        qr_s = f'{r["qRg_max"]:.2f}' if r['valid'] else '—'
        print(f'  {r["conc_mg"]:<12.2f} {r["temp"]:<8} '
              f'{rg_s:<10} {re_s:<7} {i0_s:<12} {qr_s:<10} {r["n_pts"]}')

    # Per-temperature Zimm → B2
    print()
    by_temp: dict[str, list] = {}
    for r in rows:
        if r['valid']:
            by_temp.setdefault(r['temp'], []).append(r)

    for t in sorted(by_temp):
        pts   = sorted(by_temp[t], key=lambda x: x['conc_mg'])
        c_g   = np.array([p['conc_mg'] / 1000.0 for p in pts])
        I0_v  = np.array([p['I0'] for p in pts])
        I0_e  = np.array([p['I0_err'] for p in pts])
        y     = c_g / I0_v
        y_err = np.maximum(c_g * I0_e / I0_v ** 2, 1e-30)
        if len(pts) >= 2:
            cf        = np.polyfit(c_g, y, 1, w=1.0 / y_err)
            slope, ic = float(cf[0]), float(cf[1])
            if ic > 0:
                B2 = slope / (2.0 * MW_DA * ic)
                print(f'  Zimm B2 ({t}):  2·B2·M = {slope/ic:.4g} mL/g  '
                      f'B2 = {B2:.3e} mol·mL/g²')
            else:
                print(f'  Zimm B2 ({t}):  intercept ≤ 0 — fit unreliable')
        else:
            print(f'  ({t}) only one concentration — Zimm B2 not available')

    # Save CSV
    def _f(v):
        return f'{float(v):.6g}' if np.isfinite(float(v)) else 'nan'

    csv_path = outdir / 'guinier_b2.csv'
    with open(csv_path, 'w') as fh:
        fh.write('temp,conc_mg_mL,Rg_A,Rg_err_A,I0,I0_err,'
                 'qRg_max,q_lo_A,q_hi_A,n_pts,valid,q_lo_masked_A\n')
        for r in rows:
            qlm = r.get('q_lo_masked')
            qlm_s = f'{float(qlm):.6g}' if qlm is not None else 'nan'
            fh.write(f'{r["temp"]},{r["conc_mg"]:.4f},'
                     f'{_f(r["Rg"])},{_f(r["Rg_err"])},{_f(r["I0"])},{_f(r["I0_err"])},'
                     f'{_f(r["qRg_max"])},{_f(r["q_lo"])},{_f(r["q_hi"])},'
                     f'{r["n_pts"]},{r["valid"]},{qlm_s}\n')
    print(f'  → {csv_path}')

    _plot_guinier(tc_zoom, rows, outdir)
    _plot_zimm_iq(rows, outdir)


# ── Main per-folder pipeline ───────────────────────────────────────────────────

def _temp_key(s: dict) -> str:
    return _sample_temp(s)


def process_folder(folder: Path,
                   qcut_manual: float | None = None,
                   normalize_exposure: bool = False,
                   blank_sub: bool = False,
                   blank_dir: Path | None = None,
                   blank_type: str | None = None,
                   ff_conc: float | None = None,
                   pq_dir: Path | None = None,
                   pq_comb: bool = False,
                   pq_norm_q: tuple[float, float] = (0.25, 0.40),
                   q_guinier_max: float = 0.25):
    if not folder.exists():
        print(f'[WARN] Folder not found: {folder}', file=sys.stderr)
        return

    print(f'\n=== {folder} ===')

    dat_files = sorted(f for f in folder.glob('*.dat') if not _skip(f.name))
    if not dat_files:
        print('  No valid .dat files found.')
        return

    samples = []
    for f in dat_files:
        try:
            samples.append(load_saxs(f))
        except Exception as exc:
            print(f'  [WARN] {f.name}: {exc}')

    # Cluster into q-ranges
    range_groups = cluster_qranges(samples)
    range_order  = list(range_groups.keys())   # lowest-q first
    print(f'  Q-range groups ({len(range_order)}): '
          + ', '.join(f'{r} ({len(range_groups[r])} files)' for r in range_order))

    # Blank subtraction
    plots_suffix = ''
    if blank_sub or blank_dir is not None:
        if blank_dir is not None:
            if not blank_dir.exists():
                print(f'  [WARN] Blank folder not found: {blank_dir}; skipping subtraction.',
                      file=sys.stderr)
                blank_samples = []
            else:
                bl_files = sorted(f for f in blank_dir.glob('*.dat') if not _skip(f.name))
                bl_all = []
                for f in bl_files:
                    try:
                        bl_all.append(load_saxs(f))
                    except Exception as exc:
                        print(f'  [WARN] blank {f.name}: {exc}')
                # Prefer MQ water entries; fall back to all files
                blank_samples = (
                    [s for s in bl_all if s['sample']['type'] == 'mq']
                    or [s for s in bl_all if s['sample']['type'] == 'per']
                    or bl_all
                )
                assign_qranges_from_ref(blank_samples, range_groups)
                print(f'  Blank folder: {blank_dir} '
                      f'({len(blank_samples)} blank sample(s))')
        elif blank_type is not None:
            blank_samples = _filter_by_blank_type(samples, blank_type)
            print(f'  Blank subtraction (type "{blank_type}"): '
                  f'{len(blank_samples)} sample(s) found in folder')
        else:
            blank_samples = [s for s in samples if s['sample']['type'] == 'mq']
            print(f'  Blank subtraction: {len(blank_samples)} MQ water sample(s) '
                  f'found in folder')

        if blank_samples:
            samples = subtract_blank(samples, blank_samples)
            range_groups = cluster_qranges(samples)
            range_order  = list(range_groups.keys())
            plots_suffix = '_nb'
        else:
            print('  [WARN] No blank samples found; skipping subtraction.')

    # Detect replicates within each q-range group
    rep_counter: dict[str, int] = {}
    for s in samples:
        key = f'{s["sample"]["position"]}|{s["sample"]["label"]}|{s["qrange"]}'
        rep_counter[key] = rep_counter.get(key, 0) + 1

    rep_seen: dict[str, int] = {}
    for s in samples:
        key = f'{s["sample"]["position"]}|{s["sample"]["label"]}|{s["qrange"]}'
        if rep_counter[key] > 1:
            rep_seen[key] = rep_seen.get(key, 0) + 1
            s['label'] += f' [rep {rep_seen[key]}]'

    n_rep_groups = sum(1 for v in rep_counter.values() if v > 1)
    if n_rep_groups:
        print(f'  Replicate groups: {n_rep_groups}')

    # Output directories — compute a shared timestamp so plots/ and processed_saxs/
    # are always created together and never silently overwrite prior runs.
    ts_ver  = _versioned_suffix(folder, 'plots', plots_suffix)
    plots   = make_plots_dir(folder, plots_suffix, ts_ver)
    ov_dir  = ensure(plots / 'overlay')
    ind_dir = plots / 'individuals'
    ool_dir = ensure(plots / 'overlap' / 'overlay')
    ooi_dir = ensure(plots / 'overlap' / 'individuals')
    stl_dir = ensure(plots / 'stitched' / 'overlay')
    sti_dir = ensure(plots / 'stitched' / 'individuals')
    print(f'  Output: {plots}')

    data      = make_data_dir(folder, plots_suffix, ts_ver)
    d_ov      = ensure(data / 'overlay')
    d_ind     = data / 'individuals'
    d_ool     = ensure(data / 'overlap' / 'overlay')
    d_ooi     = ensure(data / 'overlap' / 'individuals')
    d_stl     = ensure(data / 'stitched' / 'overlay')
    d_stl_zoo = ensure(data / 'stitched' / 'overlay_zoom')
    d_sti     = ensure(data / 'stitched' / 'individuals')
    print(f'  Data:   {data}')

    # 1. Overlay per q-range
    for rlabel, rsamples in range_groups.items():
        plot_overlay(rsamples, rlabel, ov_dir,
                     datdir=ensure(d_ov / rlabel))

    # 2. Individual plots
    for s in samples:
        qr_dir = ensure(ind_dir / s['qrange'])
        plot_individual(s, qr_dir,
                        datdir=ensure(d_ind / s['qrange']))

    # 3 & 4. Overlap + stitching (group by physical sample identity)
    series_list = group_by_identity(range_groups)

    # Only keep series that have data in at least 2 ranges (meaningful overlap)
    multi_range = [ser for ser in series_list
                   if sum(1 for v in ser['ranges'].values() if v) >= 2]
    single_range = [ser for ser in series_list
                    if sum(1 for v in ser['ranges'].values() if v) < 2]

    if single_range:
        print(f'  Single-range samples (no overlap): '
              f'{[s["identity"] for s in single_range]}')

    plot_overlap_overlay(multi_range, range_order, ool_dir, datdir=d_ool)
    for ser in series_list:
        plot_overlap_individual(ser, range_order, ooi_dir, datdir=d_ooi)

    # ── Global detector cross-calibration ─────────────────────────────────────
    # Estimate A_low/A_high once from all TC samples jointly, then apply the
    # same alpha to every sample so inter-sample calibration is preserved.
    alpha_estimates = []
    for ser in multi_range:
        if not all(s['sample']['type'] == 'tc'
                   for slist in ser['ranges'].values() for s in slist):
            continue
        tr: dict = {}
        for rl in range_order:
            for s in ser['ranges'].get(rl, []):
                t = _temp_key(s)
                tr.setdefault(t, {})
                if rl not in tr[t]:
                    tr[t][rl] = s
        for rl_map in tr.values():
            ordered = [rl_map[rl] for rl in range_order if rl in rl_map]
            for k in range(len(ordered) - 1):
                alpha_estimates.append(
                    estimate_detector_scale(ordered[k], ordered[k + 1]))

    if alpha_estimates:
        global_alpha = float(np.median(alpha_estimates))
        print(f'  Global detector scale α = {global_alpha:.4f} '
              f'(median of {len(alpha_estimates)} estimates, '
              f'range [{min(alpha_estimates):.3f}, {max(alpha_estimates):.3f}])')
    else:
        global_alpha = None
        print('  [WARN] Could not estimate global α; falling back to per-sample scale.')

    stitch_results = []
    for ser in multi_range:
        # Group measurements by temperature; stitch each (sample, temperature) pair.
        # For datasets with true replicates at one temperature this produces one
        # result per identity (same as before); for multi-temperature datasets it
        # produces one stitched curve per temperature per sample.
        temp_ranges: dict[str, dict[str, dict]] = {}   # temp → {rlabel: sample}
        for rlabel in range_order:
            for s in ser['ranges'].get(rlabel, []):
                t = _temp_key(s)
                temp_ranges.setdefault(t, {})
                if rlabel not in temp_ranges[t]:   # first rep at this temp+range
                    temp_ranges[t][rlabel] = s

        ident_lbl = _display_identity(ser)
        for t in sorted(temp_ranges):
            rl_map  = temp_ranges[t]
            ordered = [rl_map[rl] for rl in range_order if rl in rl_map]
            if len(ordered) < 2:
                continue
            full_lbl = f'{ident_lbl}, {t}'
            try:
                q_m, I_m, sig_m, joins = stitch_chain(
                    ordered, qcut=qcut_manual,
                    normalize_exposure=normalize_exposure,
                    alpha=global_alpha)
                conc_mg = ordered[0]['sample'].get('conc_mg')
                stitch_results.append(
                    (q_m, I_m, sig_m, joins, full_lbl, ident_lbl, t, conc_mg))
                plot_stitched_individual(q_m, I_m, sig_m, joins,
                                          ordered, range_order, sti_dir,
                                          title=full_lbl, datdir=d_sti)
                if global_alpha is not None:
                    join_str = '  '.join(
                        f'q_overlap_mid={qc:.4f} Å⁻¹ α={sc:.4f}'
                        for qc, sc in joins)
                else:
                    join_str = '  '.join(
                        f'q_cut={qc:.4f} Å⁻¹ scale='
                        + (f'{sc:.3f}' if 0.01 <= sc <= 100 else f'{sc:.2e}')
                        for qc, sc in joins)
                    if any(sc < 0.001 or sc > 1000 for _, sc in joins):
                        print(f'      [NOTE] extreme scale factor — ranges likely '
                              f'have different absolute calibrations')
                print(f'    stitched: {full_lbl}  {join_str}')
            except Exception as exc:
                print(f'  [WARN] stitch failed for {full_lbl}: {exc}')

    plot_stitched_overlay(stitch_results, stl_dir, datdir=d_stl)
    plot_stitched_overlay_zoom(stitch_results, stl_dir, datdir=d_stl_zoo)
    plot_stitched_by_temperature(stitch_results, stl_dir, datdir=d_stl)
    plot_stitched_by_sample(stitch_results, stl_dir, datdir=d_stl)
    plot_conc_norm_suite(stitch_results, stl_dir, datdir=d_stl)

    # ── S(q) from zoom-masked stitched data ────────────────────────────────────
    tc_zoom = []
    for q, I, sig, _joins, _lbl, _ident, t, conc_mg in stitch_results:
        if conc_mg is None:
            continue
        m = _zoom_mask(q, I, _GRP_XLIM, _GRP_YLIM)
        if m.sum() > 0:
            tc_zoom.append((q[m], I[m], sig[m], conc_mg, t))

    if tc_zoom:
        gb_dir = ensure(folder / 'guinier_b2')
        analyse_guinier_b2(tc_zoom, gb_dir, q_max=q_guinier_max)

    if tc_zoom:
        avail_concs = sorted({item[3] for item in tc_zoom})
        ref_c = ff_conc if ff_conc is not None else avail_concs[0]

        # ── Path A: fitted form factor from CSV ────────────────────────────────
        if pq_dir is not None:
            variant   = 'comb' if pq_comb else 'standard'
            sq_results_list: list = []
            missing_temps: list   = []
            for q, I, sig, c, t in tc_zoom:
                pq = load_pq_fit(pq_dir, t, comb=pq_comb)
                if pq is None:
                    if t not in missing_temps:
                        missing_temps.append(t)
                        print(f'  [WARN] No PQ fit file for {t} ({variant}) in '
                              f'{pq_dir}; skipping.')
                    continue
                q_pq, I_pq = pq
                try:
                    q_s, S, sigS = compute_sq_pq(
                        q, I, sig, q_pq, I_pq, c, ref_c,
                        norm_qlo=pq_norm_q[0], norm_qhi=pq_norm_q[1])
                    sq_results_list.append((q_s, S, sigS, c, t))
                except Exception as exc:
                    print(f'  [WARN] Seff(PQ) failed TC {c:g} mg/mL {t}: {exc}')

            if sq_results_list:
                sq_dir     = ensure(folder / f'sq_results_{variant}')
                sq_dat_dir = ensure(sq_dir / 'dat')
                sq_bt_dir  = ensure(sq_dir / 'by_temperature')
                sq_bc_dir  = ensure(sq_dir / 'by_concentration')
                print(f'  Seff (PQ {variant}): {len(sq_results_list)} curves '
                      f'norm=[{pq_norm_q[0]:.2f},{pq_norm_q[1]:.2f}] → {sq_dir}')
                plot_sq_by_temperature(sq_results_list, sq_bt_dir, datdir=sq_dat_dir)
                plot_sq_by_concentration(sq_results_list, sq_bc_dir)

        # ── Path B: concentration-ratio reference ──────────────────────────────
        else:
            if ref_c not in avail_concs:
                print(f'  [WARN] --ff-conc {ref_c} mg/mL not found '
                      f'(available: {avail_concs}); skipping S(q).')
            else:
                ref_by_temp = {t: (q, I, sig)
                               for q, I, sig, c, t in tc_zoom if c == ref_c}
                sq_results_list = []
                for q, I, sig, c, t in tc_zoom:
                    if c == ref_c:
                        continue
                    if t not in ref_by_temp:
                        print(f'  [WARN] No reference (TC {ref_c:g} mg/mL) at {t}; '
                              f'skipping S(q).')
                        continue
                    q_r, I_r, sig_r = ref_by_temp[t]
                    try:
                        q_s, S, sigS = compute_sq(q, I, sig, q_r, I_r, sig_r,
                                                   c, ref_c)
                        sq_results_list.append((q_s, S, sigS, c, t))
                    except Exception as exc:
                        print(f'  [WARN] S(q) failed TC {c:g} mg/mL {t}: {exc}')

                if sq_results_list:
                    sq_dir     = ensure(folder / 'sq_results')
                    sq_dat_dir = ensure(sq_dir / 'dat')
                    sq_bt_dir  = ensure(sq_dir / 'by_temperature')
                    sq_bc_dir  = ensure(sq_dir / 'by_concentration')
                    print(f'  S(q): reference TC {ref_c:g} mg/mL, '
                          f'{len(sq_results_list)} curves → {sq_dir}')
                    plot_sq_by_temperature(sq_results_list, sq_bt_dir,
                                           datdir=sq_dat_dir)
                    plot_sq_by_concentration(sq_results_list, sq_bc_dir)

    print(f'  Done.')


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Plot SAXS I(q) / Sig(q) from EDF .dat files.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument('--data', required=True,
                    help='Comma-separated folder names, e.g. 260813,260820')
    ap.add_argument('--base-dir', default='.',
                    help='Directory containing the data folders (default: cwd)')
    ap.add_argument('--qcut', type=float, default=None,
                    help='Manual stitch q-value [Å⁻¹]; auto-detect if omitted')
    ap.add_argument('--normalize-exposure', action='store_true',
                    help='Divide I by exposure time before stitching '
                         '(only if data were NOT already flux-normalised)')
    ap.add_argument('--snr', action='store_true',
                    help='Add I(q)/σ(q) panel below each plot (default: off)')
    ap.add_argument('--blank_sub', action='store_true',
                    help='Subtract MQ water blank found within each data folder; '
                         'output goes to plots_nb/ instead of plots/')
    ap.add_argument('--blank', default=None, metavar='DIR',
                    help='Name of folder (inside --base-dir) to use as blank '
                         'instead of in-folder MQ water; implies --blank_sub')
    ap.add_argument('--ff-conc', type=float, default=None, metavar='MG_ML',
                    help='TC concentration [mg/mL] to use as form-factor reference '
                         'for S(q) (default: lowest TC concentration found)')
    ap.add_argument('--pq-fit', default=None, metavar='DIR',
                    help='Directory containing fit_result_{T}.csv files (coarse-grained '
                         'form factor fits); activates Seff(q) via fitted P(q)')
    ap.add_argument('--pq-fit-comb', action='store_true',
                    help='Use fit_result_comb_{T}.csv instead of fit_result_{T}.csv')
    ap.add_argument('--pq-norm-q', nargs=2, type=float, default=[0.25, 0.40],
                    metavar=('Q_LO', 'Q_HI'),
                    help='q window [Å⁻¹] where S(q)→1 for Seff normalisation '
                         '(default: 0.25 0.40)')
    ap.add_argument('--q-guinier-max', type=float, default=0.25, metavar='A_INV',
                    help='Upper q limit [Å⁻¹] for Guinier fit / B2 extraction '
                         '(auto-trimmed to q·Rg < 1.3; default: 0.25)')
    ap.add_argument('--zoom-q', nargs=2, type=float, default=None,
                    metavar=('Q_LO', 'Q_HI'),
                    help='q window [Å⁻¹] for zoom/S(q)/Guinier data selection '
                         '(default: 0.08 0.7)')
    ap.add_argument('--zoom-i', nargs=2, type=float, default=None,
                    metavar=('I_LO', 'I_HI'),
                    help='I(q) window for zoom data selection (default: 1e-5 1e-2)')
    args = ap.parse_args()

    global _PLOT_SNR, _GRP_XLIM, _GRP_YLIM
    _PLOT_SNR = args.snr
    if args.zoom_q is not None:
        _GRP_XLIM = tuple(args.zoom_q)
    if args.zoom_i is not None:
        _GRP_YLIM = tuple(args.zoom_i)

    base       = Path(args.base_dir)
    folders    = [f.strip() for f in args.data.split(',')]
    blank_dir  = base / args.blank if args.blank else None
    blank_type = None
    if blank_dir is not None and not blank_dir.exists():
        blank_type = args.blank
        blank_dir  = None
    do_blank   = args.blank_sub or (blank_dir is not None) or (blank_type is not None)

    pq_dir = Path(args.pq_fit) if args.pq_fit else None

    for name in folders:
        process_folder(base / name,
                       qcut_manual=args.qcut,
                       normalize_exposure=args.normalize_exposure,
                       blank_sub=do_blank,
                       blank_dir=blank_dir,
                       blank_type=blank_type,
                       ff_conc=args.ff_conc,
                       pq_dir=pq_dir,
                       pq_comb=args.pq_fit_comb,
                       pq_norm_q=tuple(args.pq_norm_q),
                       q_guinier_max=args.q_guinier_max)


if __name__ == '__main__':
    main()
