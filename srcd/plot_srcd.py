"""
plot_srcd.py – SRCD data visualiser for Trp-cage osmolyte T-scan dataset.
Synchrotron CD data from AU-CD beamline, November 2026.

Methodology notes (for manuscript):
  Instrument: AU-CD beamline, Aarhus University; 10-µm path-length flow cell
    (064a10mu-1) unless stated otherwise.

  Buffer subtraction: a single buffer scan collected at 25 °C is used as the
    reference for all temperatures within each condition folder.

  Minimum wavelength cutoff (WL_MIN): a fixed cutoff is applied to all scans.
    Data below WL_MIN nm are discarded.  Default 190 nm; adjust as needed.

  Baseline normalisation (flag NORMALIZE_BASELINE): the mean CD signal in
    BASELINE_WL_MIN–BASELINE_WL_MAX nm is subtracted from every data point.
    Proteins lack optical activity in this window; the correction removes
    residual instrumental DC offset.

  Concentration-series normalisation (flag NORMALIZE_CONC_BY_CL): when True,
    CD is divided by c (mg/mL) × l (cm) to yield mdeg·mL·mg⁻¹·cm⁻¹.
    When False only path-length normalisation (÷ l_cm) is applied.

  T-scan classification: each folder follows the protocol
    "pre-scan at 25 °C → ramp 5→90 °C (2.5 °C steps) → post-scan(s) at 25 °C".
    Scans before the first file with T < RAMP_START_T are labelled pre-scan;
    scans after the last file with T > RAMP_END_T are labelled post-scan.
    Post-scans are shown with distinct grey styling to flag reversibility checks.
"""

import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11})

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(_HERE, 'raw_data')
PLOTS_DIR  = os.path.join(_HERE, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Sample / concentration constants ─────────────────────────────────────────
STOCK_MG_ML = 14.22   # mg/mL — Trp-cage stock concentration

DILUTION_CONC = {     # mg/mL derived from STOCK_MG_ML
    'stock': STOCK_MG_ML,
    '1:2':   STOCK_MG_ML / 2,
    '1:4':   STOCK_MG_ML / 4,
    '1:8':   STOCK_MG_ML / 8,
    '1:10':  STOCK_MG_ML / 10,
    '1:20':  STOCK_MG_ML / 20,
}

CELL_PATHLENGTH_UM = {   # µm
    '064a10mu-1': 10,
    '064a20mu-1': 20,
    '121a126':    99.2,
}

# ── Minimum wavelength cutoff ─────────────────────────────────────────────────
WL_MIN = 190.0   # nm

# ── Minima-analysis search windows ───────────────────────────────────────────
WIN_208      = (203, 213)  # nm — search window for the ~208 nm π→π* minimum
WIN_222      = (217, 228)  # nm — search window for the ~222 nm n→π* minimum
SMOOTH_N     = 3           # moving-average half-width before min search

# ── T-scan classification thresholds ─────────────────────────────────────────
# Protocol: 25°C pre-scan → 5→90°C ramp (2.5°C steps) → 25°C post-scan(s)
RAMP_START_T = 10.0   # °C — T below this = inside ramp (separates pre from ramp)
RAMP_END_T   = 85.0   # °C — T above this = inside ramp (separates ramp from post)

# ── Baseline normalisation ────────────────────────────────────────────────────
NORMALIZE_BASELINE = True
BASELINE_WL_MIN    = 260.0   # nm
BASELINE_WL_MAX    = 280.0   # nm

# ── Concentration-series normalisation ───────────────────────────────────────
NORMALIZE_CONC_BY_CL = True

# ── Plot flags ────────────────────────────────────────────────────────────────
PLOT_HT = False   # set True to add an HT (Servo voltage) panel to sample plots

# ── Buffer reference temperature ──────────────────────────────────────────────
BUFFER_REF_TEMP = 25.0   # °C

# ── HT → Absorbance calibration (AU-CD beamline) ─────────────────────────────
# Formula from beamline analysis spreadsheet (Tscan_TrpCage-24Nov2026):
#   Abs = log10(RC_samp/RC_buf) + log10((HT_samp^n + c) / (HT_buf^n + c))
# RC = beam ring current (column 6); HT = Servo_Volts (column 4).
# Parameters correspond to detector row 3 (C8=3) in the Overview sheet.
HT_ABS_N = 8.75      # power-law exponent
HT_ABS_C = -5000.0   # additive constant

# ── Comment overrides (labbook corrections) ───────────────────────────────────
COMMENT_OVERRIDES = {}

# ── Folder → condition label ──────────────────────────────────────────────────
TSCAN_FOLDERS = {
    'trp_cage_phos_10mM_ph_6.5':   'No osmolyte',
    'trp_cage_urea_2M':             'Urea 2M',
    'trp_cage_urea_2M_tmao_1M':     'Urea 2M + TMAO 1M',
    'trp_cage_tmao_1M':             'TMAO 1M',
    'trp_cage_urea_1M_tmao_0p5M':   'Urea 1M + TMAO 0.5M',
    'trp_cage_urea_1M':             'Urea 1M',
}

CONDITION_COLOR = {
    'No osmolyte':          '#1f77b4',
    'Urea 1M':              '#ff7f0e',
    'Urea 2M':              '#d62728',
    'TMAO 0.5M':            '#2ca02c',
    'TMAO 1M':              '#17becf',
    'Urea 1M + TMAO 0.5M':  '#9467bd',
    'Urea 2M + TMAO 1M':    '#8c564b',
}

# Styling for pre-scan and post-scans in spectra plots
PRE_STYLE  = dict(color='black',    lw=2.0, ls='-',  zorder=5)
POST_GRAYS = ['#333333', '#777777', '#aaaaaa']   # up to 3 post-scans


# ═════════════════════════════════════════════════════════════════════════════
# Parsing
# ═════════════════════════════════════════════════════════════════════════════

def parse_srcd(path):
    """
    Parse one SRCD .d00 file.  Returns dict with:
      wl, cd, sv (Servo_Volts/HT), temp, comment, cell, filepath, filename
    Returns None if no valid data rows found.
    """
    comment = ''
    cell    = ''
    rows    = []
    fname   = os.path.basename(path)

    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(';'):
                m = re.match(r'^;\s+Sample[: ]*(.+)', s)
                if m:
                    comment = m.group(1).strip()
                m2 = re.match(r'^;\s+Cell[: ]*(.+)', s)
                if m2:
                    cell = m2.group(1).strip()
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            row = []
            for p in parts:
                try:
                    row.append(float(p))
                except ValueError:
                    row.append(np.nan)
            if len(row) >= 8 and np.isfinite(row[0]):
                rows.append(row)

    if not rows:
        return None

    arr  = np.array(rows)
    wl   = arr[:, 0]
    cd   = arr[:, 1]
    sv   = arr[:, 4]   # Servo_Volts (HT)
    rc   = arr[:, 6]   # beam ring current
    temp = arr[:, 7]

    idx = np.argsort(wl)
    wl, cd, sv, rc, temp = (a[idx] for a in (wl, cd, sv, rc, temp))

    fnum = re.match(r'(F\d+)', fname)
    if fnum and fnum.group(1) in COMMENT_OVERRIDES:
        comment = COMMENT_OVERRIDES[fnum.group(1)]

    return {
        'wl':       wl,
        'cd':       cd,
        'sv':       sv,
        'rc':       rc,
        'temp':     float(np.nanmedian(temp)),
        'comment':  comment,
        'cell':     cell,
        'filepath': path,
        'filename': fname,
    }


def load_folder(folder_name):
    folder  = os.path.join(DATA_DIR, folder_name)
    paths   = sorted(glob.glob(os.path.join(folder, '*.d00')))
    return [r for p in paths if (r := parse_srcd(p)) is not None]


# ═════════════════════════════════════════════════════════════════════════════
# Preprocessing helpers
# ═════════════════════════════════════════════════════════════════════════════

def apply_wl_mask(arr, wl):
    out = arr.copy().astype(float)
    out[wl < WL_MIN] = np.nan
    return out


def baseline_correct(wl, cd):
    if not NORMALIZE_BASELINE:
        return cd
    mask = (wl >= BASELINE_WL_MIN) & (wl <= BASELINE_WL_MAX)
    return cd - np.nanmean(cd[mask]) if np.any(mask) else cd


def is_buffer(comment):
    c = comment.lower()
    return (
        'buffer' in c
        or 'blank' in c
        or 'mislabeled' in c
        or c.strip() == ''
        or ('urea' in c and 'trp' not in c)
        or ('tmao' in c and 'trp' not in c)
    )


def find_buffer_record(records):
    bufs = [r for r in records if is_buffer(r['comment'])]
    return min(bufs, key=lambda r: abs(r['temp'] - BUFFER_REF_TEMP)) if bufs else None


def interpolate_to(wl_target, wl_src, arr_src):
    return np.interp(wl_target, wl_src, arr_src, left=np.nan, right=np.nan)


def compute_absorbance(sv_samp, rc_samp, sv_buf, rc_buf, wl):
    """
    HT → Absorbance using the AU-CD beamline calibration:
      Abs = log10(RC_samp/RC_buf) + log10((HT_samp^n + c) / (HT_buf^n + c))
    A 260-280 nm baseline correction is applied to remove residual offset.
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        f_samp  = sv_samp ** HT_ABS_N + HT_ABS_C
        f_buf   = sv_buf  ** HT_ABS_N + HT_ABS_C
        abs_raw = np.log10(rc_samp / rc_buf) + np.log10(f_samp / f_buf)
    abs_raw = np.where(np.isfinite(abs_raw), abs_raw, np.nan)
    mask = (wl >= BASELINE_WL_MIN) & (wl <= BASELINE_WL_MAX) & np.isfinite(abs_raw)
    if np.any(mask):
        abs_raw = abs_raw - np.nanmean(abs_raw[mask])
    return apply_wl_mask(abs_raw, wl)


def concentration_from_comment(comment):
    """
    Return (label_str, conc_mg_mL) or (None, None).
    Keys are checked longest-first to avoid '1:2' matching inside '1:20'.
    """
    c = comment.lower()
    ordered = sorted(DILUTION_CONC.items(), key=lambda x: len(x[0]), reverse=True)
    for key, conc in ordered:
        if key == 'stock' and 'stock' in c:
            return f'{conc:.2f} mg/mL (stock)', conc
        if key != 'stock' and key in c:
            return f'{conc:.2f} mg/mL ({key})', conc
    return None, None


def pathlength_cm(cell):
    pl_um = CELL_PATHLENGTH_UM.get(cell)
    return pl_um * 1e-4 if pl_um is not None else None


# ── T-scan classification ─────────────────────────────────────────────────────

def _file_number(r):
    m = re.search(r'(\d+)', r['filename'])
    return int(m.group(1)) if m else 0


def classify_tscan_records(samples):
    """
    Split sample records into (pre_scans, tscan_scans, post_scans).

    Protocol: pre-scan at 25°C → ramp 5→90°C (2.5°C steps) → post-scan(s).
      pre   : files before the first file with T < RAMP_START_T
      tscan : from first T < RAMP_START_T to last T > RAMP_END_T (inclusive)
      post  : all files after the last T > RAMP_END_T (reversibility checks)
    """
    if not samples:
        return [], [], []

    by_num = sorted(samples, key=_file_number)
    temps  = [r['temp'] for r in by_num]

    ramp_start_i = next((i for i, t in enumerate(temps) if t < RAMP_START_T), None)
    if ramp_start_i is None:
        return [], by_num, []

    ramp_end_i = None
    for i, t in enumerate(temps):
        if t > RAMP_END_T:
            ramp_end_i = i

    if ramp_end_i is None:
        return by_num[:ramp_start_i], by_num[ramp_start_i:], []

    return (
        by_num[:ramp_start_i],
        by_num[ramp_start_i:ramp_end_i + 1],
        by_num[ramp_end_i + 1:],
    )


def _annotate_wait_times(tscan, post):
    """
    Add 'wait_min' (int) to each post-scan record: minutes elapsed between
    the last ramp scan (highest file number inside the ramp) and each post-scan,
    derived from OS modification timestamps.
    """
    if not tscan or not post:
        return
    t_ref = max(os.path.getmtime(r['filepath']) for r in tscan)
    for r in post:
        r['wait_min'] = round((os.path.getmtime(r['filepath']) - t_ref) / 60)


def _post_label(k, r):
    wait = r.get('wait_min')
    suffix = f', +{wait} min' if wait is not None else ''
    return f'Post-scan {k+1} (25 °C{suffix})'


# ═════════════════════════════════════════════════════════════════════════════
# Figure helpers
# ═════════════════════════════════════════════════════════════════════════════

def _make_2panel_fig(figsize=(9, 7)):
    fig, (ax_cd, ax_ht) = plt.subplots(
        2, 1, figsize=figsize, dpi=150,
        gridspec_kw={'hspace': 0.32},
    )
    return fig, ax_cd, ax_ht


def _make_sample_fig(figsize_2=(9, 7), figsize_3=(9, 10)):
    """Create sample figure: CD + Abs panels, plus HT panel if PLOT_HT is True."""
    if PLOT_HT:
        fig, (ax_cd, ax_ht, ax_abs) = plt.subplots(
            3, 1, figsize=figsize_3, dpi=150, gridspec_kw={'hspace': 0.35})
    else:
        fig, (ax_cd, ax_abs) = plt.subplots(
            2, 1, figsize=figsize_2, dpi=150, gridspec_kw={'hspace': 0.32})
        ax_ht = None
    return fig, ax_cd, ax_abs, ax_ht


def _style_axes(ax_cd, ax_abs, xlim, ax_ht=None):
    ax_cd.axhline(0, color='k', lw=0.5, ls='--', alpha=0.3)
    axes = [ax_cd, ax_abs] + ([ax_ht] if ax_ht is not None else [])
    for ax in axes:
        ax.set_xlabel('Wavelength (nm)', fontsize=11)
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.25)
    ax_cd.set_ylabel('CD (mdeg)', fontsize=11)
    ax_abs.axhline(0, color='k', lw=0.5, ls='--', alpha=0.3)
    ax_abs.set_ylabel('Absorbance (a.u.)', fontsize=11)
    if ax_ht is not None:
        ax_ht.set_ylabel('HT — Servo voltage (V)', fontsize=11)
        ax_ht.autoscale(axis='y')
        ylo, yhi = ax_ht.get_ylim()
        margin = (yhi - ylo) * 0.05
        ax_ht.set_ylim(ylo - margin, yhi + margin)


def _shared_legend(fig, ax_cd, ncol=1, fontsize=9):
    handles, labels = ax_cd.get_legend_handles_labels()
    if not handles:
        return
    fig.subplots_adjust(right=0.72)
    fig.legend(
        handles, labels,
        loc='center left', bbox_to_anchor=(0.73, 0.5),
        ncol=ncol, fontsize=fontsize, framealpha=0.9, borderaxespad=0,
    )


def _buf_ref(buf, wl_ref):
    """Return baseline-corrected + wl-masked buffer CD, SV, and RC on wl_ref grid."""
    buf_cd = apply_wl_mask(
        interpolate_to(wl_ref, buf['wl'], baseline_correct(buf['wl'], buf['cd'])),
        wl_ref,
    )
    buf_sv = apply_wl_mask(interpolate_to(wl_ref, buf['wl'], buf['sv']), wl_ref)
    buf_rc = interpolate_to(wl_ref, buf['wl'], buf['rc'])
    return buf_cd, buf_sv, buf_rc


def _net_cd(r, wl_ref, buf_cd):
    """Buffer-subtracted, baseline-corrected, wl-masked CD on wl_ref grid."""
    wl = r['wl']
    cd = baseline_correct(wl, r['cd'])
    buf_i = interpolate_to(wl, wl_ref, buf_cd)
    return apply_wl_mask(cd - buf_i, wl)


def _net_sv(r):
    return apply_wl_mask(r['sv'], r['wl'])


def _net_abs(r, wl_ref, buf_sv, buf_rc):
    """Absorbance for one record relative to the buffer reference."""
    sv = apply_wl_mask(interpolate_to(wl_ref, r['wl'], r['sv']), wl_ref)
    rc = interpolate_to(wl_ref, r['wl'], r['rc'])
    return compute_absorbance(sv, rc, buf_sv, buf_rc, wl_ref)


def _add_pre_post_spectra(ax_cd, ax_abs, pre, post, wl_ref, buf_cd, buf_sv, buf_rc,
                          ax_ht=None):
    """
    Overlay pre-scan and post-scan spectra on CD and Abs axes (and HT if provided).
    Pre-scan: black.  Post-scans: descending shades of grey.
    Returns handles/labels for the shared legend.
    """
    handles, labels = [], []

    if pre:
        r  = pre[0]
        h, = ax_cd.plot(r['wl'], _net_cd(r, wl_ref, buf_cd),
                        label='Pre-scan (25 °C)', **PRE_STYLE)
        ax_abs.plot(r['wl'], _net_abs(r, wl_ref, buf_sv, buf_rc), **PRE_STYLE)
        if ax_ht is not None:
            ax_ht.plot(r['wl'], _net_sv(r), **PRE_STYLE)
        handles.append(h); labels.append('Pre-scan (25 °C)')

    for k, r in enumerate(post):
        col = POST_GRAYS[min(k, len(POST_GRAYS) - 1)]
        lab = _post_label(k, r)
        kw  = dict(color=col, lw=2.0, ls='--', zorder=5)
        h,  = ax_cd.plot(r['wl'], _net_cd(r, wl_ref, buf_cd), label=lab, **kw)
        ax_abs.plot(r['wl'], _net_abs(r, wl_ref, buf_sv, buf_rc), **kw)
        if ax_ht is not None:
            ax_ht.plot(r['wl'], _net_sv(r), **kw)
        handles.append(h); labels.append(lab)

    return handles, labels


# ═════════════════════════════════════════════════════════════════════════════
# T-scan spectra plot
# ═════════════════════════════════════════════════════════════════════════════

def plot_tscan(folder_name, condition, outname):
    """
    Two-panel figure (CD + HT) for a T-scan folder.
    T-scan scans coloured by temperature (plasma + colorbar).
    Pre-scan: black solid.  Post-scans: descending grey dashed (labelled).
    CD is buffer-subtracted; buffer shown in HT panel as dashed reference.
    """
    records = load_folder(folder_name)
    if not records:
        print(f'[skip] {folder_name}: no data'); return

    buf = find_buffer_record(records)
    if buf is None:
        print(f'[warn] {folder_name}: no buffer found'); return

    all_samples = [r for r in records if not is_buffer(r['comment'])]
    pre, tscan, post = classify_tscan_records(all_samples)
    if not tscan:
        print(f'[skip] {folder_name}: no T-scan scans'); return
    _annotate_wait_times(tscan, post)

    tscan_sorted = sorted(tscan, key=lambda r: r['temp'])
    temps  = np.array([r['temp'] for r in tscan_sorted])
    t_min, t_max = temps.min(), temps.max()
    cmap   = plt.get_cmap('plasma')
    norm   = mcolors.Normalize(vmin=t_min, vmax=t_max)

    wl_ref = tscan_sorted[0]['wl']
    buf_cd, buf_sv, buf_rc = _buf_ref(buf, wl_ref)

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig(figsize_2=(8, 7), figsize_3=(8, 10))

    # T-scan scans
    for r in tscan_sorted:
        col = cmap(norm(r['temp']))
        ax_cd.plot(r['wl'], _net_cd(r, wl_ref, buf_cd),          lw=0.9, color=col)
        ax_abs.plot(r['wl'], _net_abs(r, wl_ref, buf_sv, buf_rc), lw=0.9, color=col)
        if ax_ht is not None:
            ax_ht.plot(r['wl'], _net_sv(r), lw=0.9, color=col)

    # Pre / post
    _add_pre_post_spectra(ax_cd, ax_abs, pre, post, wl_ref, buf_cd, buf_sv, buf_rc,
                          ax_ht=ax_ht)

    # Buffer reference in HT panel
    if ax_ht is not None:
        ax_ht.plot(wl_ref, buf_sv, lw=1.5, color='k', ls=':', label='Buffer (25 °C)')
        ax_ht.legend(fontsize=9, framealpha=0.9, loc='upper right')

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_cd.set_ylabel('CD (mdeg, buffer-subtracted)', fontsize=11)

    title = f'Trp-cage  {condition}  — SRCD T-scan'
    if NORMALIZE_BASELINE:
        title += f'\n(baseline corrected: {BASELINE_WL_MIN:.0f}–{BASELINE_WL_MAX:.0f} nm)'
    fig.suptitle(title, fontsize=12)

    # Pre/post legend (top of CD panel)
    pre_post_h = []
    pre_post_l = []
    if pre:
        h, = ax_cd.plot([], [], **PRE_STYLE, label='Pre-scan (25 °C)')
        pre_post_h.append(h); pre_post_l.append('Pre-scan (25 °C)')
    for k, r in enumerate(post):
        col = POST_GRAYS[min(k, len(POST_GRAYS) - 1)]
        lab = _post_label(k, r)
        h, = ax_cd.plot([], [], color=col, lw=2.0, ls='--', label=lab)
        pre_post_h.append(h); pre_post_l.append(lab)
    if pre_post_h:
        ax_cd.legend(pre_post_h, pre_post_l, fontsize=8.5, framealpha=0.9,
                     loc='lower right')

    # Colorbar for temperature
    fig.subplots_adjust(right=0.85)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.87, 0.12, 0.03, 0.75])
    fig.colorbar(sm, cax=cbar_ax).set_label('Temperature (°C)', fontsize=10)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Reversibility plot  (CD + HT vs λ for the 25 °C checkpoints only)
# ═════════════════════════════════════════════════════════════════════════════

def plot_reversibility(folder_name, condition, outname):
    """
    Two-panel figure showing buffer-subtracted CD and HT vs wavelength for:
      • pre-scan (25 °C, taken before the ramp)
      • T-scan 25 °C scan (the step within the ramp at ~25 °C)
      • post-scan(s) (25 °C reversibility checks after the ramp)
    """
    records = load_folder(folder_name)
    if not records:
        print(f'[skip reversibility] {folder_name}: no data'); return

    buf = find_buffer_record(records)
    if buf is None:
        print(f'[warn reversibility] {folder_name}: no buffer'); return

    all_samples = [r for r in records if not is_buffer(r['comment'])]
    pre, tscan, post = classify_tscan_records(all_samples)
    _annotate_wait_times(tscan, post)

    # Find the T-scan scan closest to 25 °C
    tscan_25 = min(tscan, key=lambda r: abs(r['temp'] - BUFFER_REF_TEMP)) if tscan else None

    wl_ref = (pre[0] if pre else tscan_25 if tscan_25 else post[0])['wl']
    buf_cd, buf_sv, buf_rc = _buf_ref(buf, wl_ref)

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig(figsize_2=(9, 7), figsize_3=(9, 10))
    cmap = plt.get_cmap('plasma')
    t_min = min(r['temp'] for r in tscan) if tscan else 5.0
    t_max = max(r['temp'] for r in tscan) if tscan else 90.0
    norm  = mcolors.Normalize(vmin=t_min, vmax=t_max)

    def _plot_pair(r, label, **kw):
        h, = ax_cd.plot(r['wl'], _net_cd(r, wl_ref, buf_cd), label=label, **kw)
        ax_abs.plot(r['wl'], _net_abs(r, wl_ref, buf_sv, buf_rc), **kw)
        if ax_ht is not None:
            ax_ht.plot(r['wl'], _net_sv(r), **kw)
        return h

    if pre:
        _plot_pair(pre[0], 'Pre-scan (25 °C)', **PRE_STYLE)

    if tscan_25 is not None:
        col = cmap(norm(tscan_25['temp']))
        _plot_pair(tscan_25, 'T-scan 25 °C (within ramp)',
                   color=col, lw=2.0, ls='-', zorder=4)

    for k, r in enumerate(post):
        col = POST_GRAYS[min(k, len(POST_GRAYS) - 1)]
        _plot_pair(r, _post_label(k, r), color=col, lw=2.0, ls='--', zorder=5)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_cd.set_ylabel('CD (mdeg, buffer-subtracted)', fontsize=11)
    fig.suptitle(
        f'Trp-cage  {condition}  — Reversibility at 25 °C\n'
        '(pre-scan / mid-ramp / post-scan comparison)',
        fontsize=12,
    )
    _shared_legend(fig, ax_cd, fontsize=9)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Buffer T-scan (urea_2M)
# ═════════════════════════════════════════════════════════════════════════════

def plot_buffer_tscan(folder_name, condition, outname):
    records = load_folder(folder_name)
    if not records:
        print(f'[skip] {folder_name}: no data'); return

    records.sort(key=lambda r: r['temp'])
    temps  = np.array([r['temp'] for r in records])
    t_min, t_max = temps.min(), temps.max()
    if t_min == t_max:
        t_max += 1

    # Use 25 °C scan as absorbance reference
    ref = min(records, key=lambda r: abs(r['temp'] - BUFFER_REF_TEMP))
    wl_ref = ref['wl']
    ref_sv = apply_wl_mask(ref['sv'], wl_ref)
    ref_rc = ref['rc']

    cmap = plt.get_cmap('plasma')
    norm = mcolors.Normalize(vmin=t_min, vmax=t_max)

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig(figsize_2=(8, 7), figsize_3=(8, 10))
    for r in records:
        col = cmap(norm(r['temp']))
        wl  = r['wl']
        ax_cd.plot(wl, apply_wl_mask(baseline_correct(wl, r['cd']), wl), lw=0.9, color=col)
        sv  = apply_wl_mask(interpolate_to(wl_ref, wl, r['sv']), wl_ref)
        rc  = interpolate_to(wl_ref, wl, r['rc'])
        ax_abs.plot(wl_ref, compute_absorbance(sv, rc, ref_sv, ref_rc, wl_ref),
                    lw=0.9, color=col)
        if ax_ht is not None:
            ax_ht.plot(wl, _net_sv(r), lw=0.9, color=col)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_abs.set_ylabel('Absorbance rel. 25 °C (a.u.)', fontsize=11)
    fig.suptitle(f'{condition}  — Buffer T-scan', fontsize=12)
    fig.subplots_adjust(right=0.85)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, cax=fig.add_axes([0.87, 0.12, 0.03, 0.75])).set_label(
        'Temperature (°C)', fontsize=10)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Single-temperature (Trp_cage_tmao_0p5)
# ═════════════════════════════════════════════════════════════════════════════

def plot_single_temp(folder_name, condition, outname):
    records = load_folder(folder_name)
    if not records:
        print(f'[skip] {folder_name}: no data'); return

    buf     = find_buffer_record(records)
    samples = [r for r in records if not is_buffer(r['comment'])]
    if buf is None or not samples:
        print(f'[skip] {folder_name}: missing buffer or sample'); return

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig()
    cmap = plt.get_cmap('tab10')
    wl_ref = samples[0]['wl']
    buf_cd, buf_sv, buf_rc = _buf_ref(buf, wl_ref)

    for i, r in enumerate(samples):
        col = cmap(i)
        lab = f'{r["comment"]}  ({r["temp"]:.0f} °C)'
        ax_cd.plot(r['wl'], _net_cd(r, wl_ref, buf_cd),          lw=1.5, color=col, label=lab)
        ax_abs.plot(r['wl'], _net_abs(r, wl_ref, buf_sv, buf_rc), lw=1.5, color=col)
        if ax_ht is not None:
            ax_ht.plot(r['wl'], _net_sv(r), lw=1.5, color=col)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_cd.set_ylabel('CD (mdeg, buffer-subtracted)', fontsize=11)
    fig.suptitle(f'Trp-cage  {condition}  — 25 °C  (buffer-subtracted)', fontsize=12)
    _shared_legend(fig, ax_cd)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Concentration series
# ═════════════════════════════════════════════════════════════════════════════

def plot_conc_series(folder_name, outname):
    records = load_folder(folder_name)
    if not records:
        print(f'[skip] {folder_name}: no data'); return

    buf_map = {}
    for r in records:
        if is_buffer(r['comment']):
            cell = r['cell']
            if (cell not in buf_map or
                    abs(r['temp'] - BUFFER_REF_TEMP) <
                    abs(buf_map[cell]['temp'] - BUFFER_REF_TEMP)):
                buf_map[cell] = r
    fallback_buf = next(iter(buf_map.values())) if buf_map else None

    cd_ylabel = ('CD (mdeg · mL · mg⁻¹ · cm⁻¹)' if NORMALIZE_CONC_BY_CL
                 else 'CD (mdeg · cm⁻¹)')

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig(figsize_2=(9, 7), figsize_3=(9, 10))
    cmap = plt.get_cmap('tab10')
    idx  = 0

    for r in records:
        wl    = r['wl']
        cell  = r['cell']
        pl_cm = pathlength_cm(cell)
        pl_um = CELL_PATHLENGTH_UM.get(cell, '?')

        conc_str, conc_val = concentration_from_comment(r['comment'])
        lab = f'{conc_str}  [{pl_um} µm]' if conc_str else f'{r["comment"]}  [{pl_um} µm]'

        buf = buf_map.get(cell) or fallback_buf
        buf_cd_arr = (interpolate_to(wl, buf['wl'], baseline_correct(buf['wl'], buf['cd']))
                      if buf else np.zeros_like(wl))
        buf_sv_arr = (interpolate_to(wl, buf['wl'], buf['sv'])
                      if buf else np.ones_like(wl))
        buf_rc_arr = (interpolate_to(wl, buf['wl'], buf['rc'])
                      if buf else np.ones_like(wl))

        cd_net = apply_wl_mask(baseline_correct(wl, r['cd']) - buf_cd_arr, wl)
        abs_m  = compute_absorbance(apply_wl_mask(r['sv'], wl), r['rc'],
                                    buf_sv_arr, buf_rc_arr, wl) if buf else None

        if pl_cm is not None:
            scale = (pl_cm * conc_val) if (NORMALIZE_CONC_BY_CL and conc_val) else pl_cm
            cd_net = cd_net / scale

        col = cmap(idx % 10); idx += 1
        ls, lw = ('--', 1.2) if is_buffer(r['comment']) else ('-', 1.5)
        ax_cd.plot(wl, cd_net, lw=lw, ls=ls, color=col, label=lab)
        if abs_m is not None:
            ax_abs.plot(wl, abs_m, lw=lw, ls=ls, color=col)
        if ax_ht is not None:
            ax_ht.plot(wl, apply_wl_mask(r['sv'], wl), lw=lw, ls=ls, color=col)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_cd.set_ylabel(cd_ylabel, fontsize=10)
    norm_note = 'c × l normalised' if NORMALIZE_CONC_BY_CL else 'path-length normalised'
    fig.suptitle(f'Trp-cage concentration series  ({norm_note})\n(dashed = buffer)',
                 fontsize=11)
    _shared_legend(fig, ax_cd, fontsize=8)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Signal-sensitivity / osmolyte baselines
# ═════════════════════════════════════════════════════════════════════════════

def plot_signal_sensitivity(folder_name, outname):
    records = load_folder(folder_name)
    if not records:
        print(f'[skip] {folder_name}: no data'); return

    # Plain phosphate buffer (no osmolyte) as absorbance reference
    def _is_plain_buffer(comment):
        c = comment.lower()
        return is_buffer(comment) and 'urea' not in c and 'tmao' not in c

    plain_bufs = [r for r in records if _is_plain_buffer(r['comment'])]
    ref = (min(plain_bufs, key=lambda r: abs(r['temp'] - BUFFER_REF_TEMP))
           if plain_bufs else records[0])
    wl_ref = ref['wl']
    ref_sv = apply_wl_mask(ref['sv'], wl_ref)
    ref_rc = ref['rc']

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig()
    cmap = plt.get_cmap('tab10')

    for i, r in enumerate(records):
        wl  = r['wl']
        col = cmap(i % 10)
        ls, lw = ('--', 1.2) if is_buffer(r['comment']) else ('-', 1.5)
        pl_um = CELL_PATHLENGTH_UM.get(r['cell'], '?')
        lab   = f'{r["comment"]}  ({r["temp"]:.0f} °C)  [{pl_um} µm]'
        ax_cd.plot(wl, apply_wl_mask(baseline_correct(wl, r['cd']), wl),
                   lw=lw, ls=ls, color=col, label=lab)
        sv = apply_wl_mask(interpolate_to(wl_ref, wl, r['sv']), wl_ref)
        rc = interpolate_to(wl_ref, wl, r['rc'])
        ax_abs.plot(wl_ref, compute_absorbance(sv, rc, ref_sv, ref_rc, wl_ref),
                    lw=lw, ls=ls, color=col)
        if ax_ht is not None:
            ax_ht.plot(wl, _net_sv(r), lw=lw, ls=ls, color=col)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_abs.set_ylabel('Absorbance rel. plain buffer (a.u.)', fontsize=11)
    fig.suptitle('Signal sensitivity / osmolyte baselines', fontsize=12)
    _shared_legend(fig, ax_cd, fontsize=8.5)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# 25 °C cross-condition comparison
# ═════════════════════════════════════════════════════════════════════════════

def plot_comparison_25C():
    datasets = []
    for folder, condition in TSCAN_FOLDERS.items():
        records = load_folder(folder)
        if not records:
            continue
        buf = find_buffer_record(records)
        if buf is None:
            continue
        all_samples = [r for r in records if not is_buffer(r['comment'])]
        _, tscan, _ = classify_tscan_records(all_samples)
        if not tscan:
            continue
        sam = min(tscan, key=lambda r: abs(r['temp'] - BUFFER_REF_TEMP))
        wl_ref = sam['wl']
        buf_cd, buf_sv, buf_rc = _buf_ref(buf, wl_ref)
        datasets.append({
            'condition': condition,
            'wl':   wl_ref,
            'cd':   _net_cd(sam, wl_ref, buf_cd),
            'sv':   _net_sv(sam),
            'ab':   _net_abs(sam, wl_ref, buf_sv, buf_rc),
            'temp': sam['temp'],
        })

    tmao05 = load_folder('Trp_cage_tmao_0p5')
    if tmao05:
        buf = find_buffer_record(tmao05)
        samples = [r for r in tmao05 if not is_buffer(r['comment'])]
        if buf and samples:
            sam = samples[0]
            wl_ref = sam['wl']
            buf_cd, buf_sv, buf_rc = _buf_ref(buf, wl_ref)
            datasets.append({
                'condition': 'TMAO 0.5M',
                'wl':   wl_ref,
                'cd':   _net_cd(sam, wl_ref, buf_cd),
                'sv':   _net_sv(sam),
                'ab':   _net_abs(sam, wl_ref, buf_sv, buf_rc),
                'temp': sam['temp'],
            })

    if not datasets:
        print('[skip] comparison plot: no data'); return

    fig, ax_cd, ax_abs, ax_ht = _make_sample_fig(figsize_2=(9, 7), figsize_3=(9, 10))
    for d in datasets:
        col = CONDITION_COLOR.get(d['condition'], 'gray')
        lab = f'{d["condition"]}  ({d["temp"]:.0f} °C)'
        ax_cd.plot(d['wl'], d['cd'], lw=1.8, color=col, label=lab)
        ax_abs.plot(d['wl'], d['ab'], lw=1.8, color=col)
        if ax_ht is not None:
            ax_ht.plot(d['wl'], d['sv'], lw=1.8, color=col)

    _style_axes(ax_cd, ax_abs, xlim=(WL_MIN - 2, 285), ax_ht=ax_ht)
    ax_cd.set_ylabel('CD (mdeg, buffer-subtracted)', fontsize=11)
    fig.suptitle('Trp-cage  — all osmolyte conditions at 25 °C\n'
                 '(T-scan 25 °C step; buffer-subtracted)', fontsize=12)
    _shared_legend(fig, ax_cd, fontsize=9)

    out = os.path.join(PLOTS_DIR, 'comparison_25C.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Minima analysis helpers
# ═════════════════════════════════════════════════════════════════════════════

def _moving_average(arr, n):
    kernel = np.ones(2 * n + 1) / (2 * n + 1)
    return np.convolve(arr, kernel, mode='same')


def find_minima(wl, cd):
    """
    Locate CD minimum (most negative) within WIN_208 and WIN_222.
    Returns (wl_208, cd_208, wl_222, cd_222), NaN if window has < 3 points.
    """
    out = {}
    for tag, (lo, hi) in (('208', WIN_208), ('222', WIN_222)):
        mask = (wl >= lo) & (wl <= hi) & np.isfinite(cd)
        if mask.sum() < 3:
            out[tag] = (np.nan, np.nan); continue
        wl_w, cd_w = wl[mask], cd[mask]
        idx = np.argmin(_moving_average(cd_w, SMOOTH_N))
        out[tag] = (wl_w[idx], cd_w[idx])
    return (*out['208'], *out['222'])



def extract_tscan_minima(folder_name):
    """
    Returns dict with per-temperature minima for the T-scan proper (pre/post excluded).
    Also returns pre-scan and post-scan minima as separate lists.
    """
    records = load_folder(folder_name)
    if not records:
        return None
    buf = find_buffer_record(records)
    if buf is None:
        return None
    all_samples = [r for r in records if not is_buffer(r['comment'])]
    pre, tscan, post = classify_tscan_records(all_samples)
    if not tscan:
        return None
    _annotate_wait_times(tscan, post)

    wl_ref = tscan[0]['wl']
    buf_cd, *_ = _buf_ref(buf, wl_ref)

    def _minima_for(r):
        cd_net = _net_cd(r, wl_ref, buf_cd)
        return find_minima(r['wl'], cd_net)   # wl_208, cd_208, wl_222, cd_222

    # T-scan (sorted by temperature)
    tscan_sorted = sorted(tscan, key=lambda r: r['temp'])
    rows = [_minima_for(r) for r in tscan_sorted]
    temps  = np.array([r['temp']  for r in tscan_sorted])
    wl208  = np.array([row[0]     for row in rows])
    cd208  = np.array([row[1]     for row in rows])
    wl222  = np.array([row[2]     for row in rows])
    cd222  = np.array([row[3]     for row in rows])
    ratio  = np.where((np.isfinite(cd208) & np.isfinite(cd222) & (cd222 != 0)),
                      cd208 / cd222, np.nan)

    # Pre and post (each is a small list of dicts)
    def _point(r):
        w8, c8, w22, c22 = _minima_for(r)
        rat = c8 / c22 if (np.isfinite(c8) and np.isfinite(c22) and c22 != 0) else np.nan
        d = dict(temp=r['temp'], wl_208=w8, cd_208=c8,
                 wl_222=w22, cd_222=c22, ratio=rat)
        if 'wait_min' in r:
            d['wait_min'] = r['wait_min']
        return d

    return {
        'temps':  temps,
        'wl_208': wl208, 'cd_208': cd208,
        'wl_222': wl222, 'cd_222': cd222,
        'ratio':  ratio,
        'pre':    [_point(r) for r in pre],
        'post':   [_point(r) for r in post],
    }


# ─────────────────────────────────────────────────────────────────────────────

def _plot_minima_axes(ax_r, ax_208, ax_222, temps, ratio, wl208, wl222,
                      pre_points, post_points,
                      color='#1f77b4', label=None, show_pre_post=True):
    """
    Plot ratio and wavelength-shift panels for one condition.
    Pre-scan: black ★.  Post-scans: grey ■ (shades).
    """
    ok = np.isfinite(ratio)
    kw = dict(lw=1.4, color=color, ms=4)

    ax_r.plot(temps[ok],              ratio[ok],  'o-', **kw, label=label)
    ax_208.plot(temps[np.isfinite(wl208)], wl208[np.isfinite(wl208)], 's-', **kw)
    ax_222.plot(temps[np.isfinite(wl222)], wl222[np.isfinite(wl222)], 'D-', **kw)

    if not show_pre_post:
        return

    # Pre-scan marker (black ★, offset left)
    for p in pre_points:
        t_off = p['temp'] - 1.5
        for ax, val in ((ax_r, p['ratio']), (ax_208, p['wl_208']), (ax_222, p['wl_222'])):
            if np.isfinite(val):
                ax.plot(t_off, val, '*', ms=10, color='black', zorder=6,
                        label='Pre-scan' if ax is ax_r else None)

    # Post-scan markers (grey ■, offset right, different shades)
    for k, p in enumerate(post_points):
        col   = POST_GRAYS[min(k, len(POST_GRAYS) - 1)]
        t_off = p['temp'] + 1.5 + k * 1.5
        wait  = p.get('wait_min')
        lab_r = f'Post-scan {k+1}' + (f' (+{wait} min)' if wait is not None else '')
        for ax, val in ((ax_r, p['ratio']), (ax_208, p['wl_208']), (ax_222, p['wl_222'])):
            if np.isfinite(val):
                ax.plot(t_off, val, 's', ms=7, color=col, zorder=6,
                        label=lab_r if ax is ax_r else None)


def plot_minima_analysis(folder_name, condition, outname):
    """Three-panel figure vs temperature: ratio, λ(208), λ(222)."""
    data = extract_tscan_minima(folder_name)
    if data is None:
        print(f'[skip minima] {folder_name}'); return

    fig, (ax_r, ax_208, ax_222) = plt.subplots(
        3, 1, figsize=(8, 8), dpi=150, gridspec_kw={'hspace': 0.40})

    _plot_minima_axes(
        ax_r, ax_208, ax_222,
        data['temps'], data['ratio'], data['wl_208'], data['wl_222'],
        data['pre'], data['post'],
        color='#1f77b4', label=condition,
    )

    ax_r.axhline(1.0,  color='gray', lw=0.8, ls='--', alpha=0.5, label='ratio = 1')
    ax_208.axhline(208, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax_222.axhline(222, color='gray', lw=0.8, ls='--', alpha=0.5)

    ax_r.set_ylabel('θ(208) / θ(222)',           fontsize=11)
    ax_208.set_ylabel('λ of ~208 nm min (nm)',   fontsize=11)
    ax_222.set_ylabel('λ of ~222 nm min (nm)',   fontsize=11)

    t_all = np.concatenate([data['temps'],
                             [p['temp'] for p in data['pre'] + data['post']]])
    xlim = (t_all.min() - 4, t_all.max() + 6)

    for ax in (ax_r, ax_208, ax_222):
        ax.set_xlabel('Temperature (°C)', fontsize=11)
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.25)

    # Combined legend (ratio panel)
    ax_r.legend(fontsize=8.5, framealpha=0.9, loc='upper left')

    fig.suptitle(f'Trp-cage  {condition}  — CD minima analysis\n(buffer-subtracted)',
                 fontsize=12)

    out = os.path.join(PLOTS_DIR, outname)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


def plot_minima_comparison():
    """All conditions on one 3-panel figure; pre/post shown per condition."""
    fig, (ax_r, ax_208, ax_222) = plt.subplots(
        3, 1, figsize=(9, 9), dpi=150, gridspec_kw={'hspace': 0.40})

    for folder, condition in TSCAN_FOLDERS.items():
        data = extract_tscan_minima(folder)
        if data is None:
            continue
        col = CONDITION_COLOR.get(condition, 'gray')
        _plot_minima_axes(
            ax_r, ax_208, ax_222,
            data['temps'], data['ratio'], data['wl_208'], data['wl_222'],
            data['pre'], data['post'],
            color=col, label=condition, show_pre_post=False,
        )

    ax_r.axhline(1.0,  color='gray', lw=0.8, ls='--', alpha=0.5)
    ax_208.axhline(208, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax_222.axhline(222, color='gray', lw=0.8, ls='--', alpha=0.5)

    ax_r.set_ylabel('θ(208) / θ(222)',         fontsize=11)
    ax_208.set_ylabel('λ of ~208 nm min (nm)', fontsize=11)
    ax_222.set_ylabel('λ of ~222 nm min (nm)', fontsize=11)

    for ax in (ax_r, ax_208, ax_222):
        ax.set_xlabel('Temperature (°C)', fontsize=11)
        ax.grid(True, alpha=0.25)

    fig.suptitle('Trp-cage  — CD minima analysis, all conditions\n'
                 '(grey × = outlier masked)', fontsize=12)

    handles, labels = ax_r.get_legend_handles_labels()
    fig.subplots_adjust(right=0.72)
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.73, 0.5),
               fontsize=9, framealpha=0.9, borderaxespad=0)

    out = os.path.join(PLOTS_DIR, 'minima_comparison_all.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print('=== SRCD plotting ===')
    print(f'  WL_MIN              = {WL_MIN} nm')
    print(f'  NORMALIZE_BASELINE  = {NORMALIZE_BASELINE}'
          f'  ({BASELINE_WL_MIN:.0f}–{BASELINE_WL_MAX:.0f} nm)')
    print(f'  NORMALIZE_CONC_BY_CL= {NORMALIZE_CONC_BY_CL}')
    print(f'  BUFFER_REF_TEMP     = {BUFFER_REF_TEMP} °C')
    print(f'  RAMP_START_T / END  = {RAMP_START_T} / {RAMP_END_T} °C')
    print(f'  PLOT_HT             = {PLOT_HT}')
    print()

    for folder, condition in TSCAN_FOLDERS.items():
        plot_tscan(folder, condition, f'{folder}_tscan.png')
        plot_reversibility(folder, condition, f'{folder}_reversibility.png')
        plot_minima_analysis(folder, condition, f'{folder}_minima.png')

    plot_minima_comparison()

    plot_buffer_tscan('urea_2M', 'Buffer + Urea 2M', 'urea_2M_buffer_tscan.png')
    plot_single_temp('Trp_cage_tmao_0p5', 'TMAO 0.5M', 'Trp_cage_tmao_0p5_25C.png')
    plot_conc_series('trp_cage_conc_series', 'trp_cage_conc_series.png')
    plot_signal_sensitivity('signal_sensitivity_buffer_osmolytes',
                            'signal_sensitivity_buffer_osmolytes.png')
    plot_comparison_25C()

    print('\nDone.')


if __name__ == '__main__':
    main()
