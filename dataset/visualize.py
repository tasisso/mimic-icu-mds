import os
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.widgets import Slider
from scipy.signal import find_peaks

from ehr_utils import DRUG_GROUPS, DRUGS

SIG_UNITS = {'ABP': 'mmHg', 'CVP': 'mmHg', 'PAP': 'mmHg', 'PLETH': 'NU', 'RESP': 'NU',
             'I': 'mV', 'II': 'mV', 'III': 'mV', 'V': 'mV', 'AVR': 'mV'}
UNIT_DRUGS = {'vasopressin', 'heparin'}      # standardized to units/min; every other drug is mcg/kg/min


def visualize_meds(h5_path, med_labels=None, signals=('ABP', 'II', 'PLETH'), window=1, windows=None):
    """Interactive view of one recording: drug rates, drug / group flags and channel availability per 60 s window, and
    the waveforms of the window picked with the slider (or the left / right keys, `window` windows per press).

    h5_path:    data/hdf5/p<subject>_<record>.h5 from full_preprocessing.py.
    med_labels: drugs to plot the rate of (columns of windows.parquet); None = every drug given in this recording. `neq` is
                always added.
    signals:    channels to plot the waveform of; the ones not in the file are skipped.
    windows:    windows.parquet as a DataFrame (pass it when plotting several recordings); None = read it from the
                data folder of h5_path.
    Returns the figure; keep a reference to it in a notebook, otherwise the slider stops responding.
    """
    h5_path = Path(h5_path)
    with h5py.File(h5_path, 'r') as f:
        attrs = dict(f.attrs)
        fs, n_chunks = int(attrs['fs']), int(attrs['n_chunks'])
        chunk_size = fs * int(attrs['window_sec'])
        all_wave_types = list(f.keys())
        waves, wave_avail = {}, {}
        for sig in all_wave_types:
            arr = f[sig][:n_chunks * chunk_size].reshape(n_chunks, chunk_size)   # chunk k = window k
            wave_avail[sig] = np.isnan(arr).mean(axis=1)                         # fraction NaN per window
            if sig in signals:
                waves[sig] = arr
    waves = {sig: waves[sig] for sig in signals if sig in waves}

    if windows is None:
        windows = pd.read_parquet(h5_path.parent.parent / 'windows.parquet')
    med_data = (windows[windows['record_id'] == attrs['record_id']].set_index('chunk_id')
                .reindex(range(n_chunks)))
    if med_labels is None:
        med_labels = [d for d in DRUGS if (med_data[d] > 0).any()]

    n_sigs = len(waves)
    n_wave_types = len(all_wave_types)

    # rate line plots: the requested drugs, then neq
    rate_labels = [med for med in med_labels if med in med_data] + ['neq']
    n_rate = len(rate_labels)

    # one heatmap of the on flags: the requested drugs (rate > 0), then the drug groups
    on_matrix = np.array([(med_data[med] > 0) for med in med_labels if med in med_data]
                         + [med_data[g].astype(float) for g in DRUG_GROUPS], dtype=float)
    on_labels = [med for med in med_labels if med in med_data] + DRUG_GROUPS
    n_on = len(on_labels)

    # --- layout ---
    unit_height = 0.6
    spacer_ratio = 0.3

    on_heatmap_ratio = max(2, n_on * 0.4)
    wave_avail_ratio = max(1.5, n_wave_types * 0.4)

    ratios = (
        [1.2] * n_rate + [spacer_ratio]
        + [on_heatmap_ratio] + [spacer_ratio]
        + [wave_avail_ratio] + [spacer_ratio]
        + [2] * n_sigs
    )
    total_ratio_units = sum(ratios)

    top_margin_in = 0.5
    bottom_gap_in = 0.35
    slider_height_in = 0.2
    bottom_pad_in = 0.15
    fixed_margin_in = 1.2

    fig_height = total_ratio_units * unit_height + fixed_margin_in
    bottom_margin_in = bottom_gap_in + slider_height_in + bottom_pad_in
    gs_top = 1 - (top_margin_in + 0.1) / fig_height
    gs_bottom = bottom_margin_in / fig_height
    slider_bottom_frac = bottom_pad_in / fig_height
    slider_height_frac = slider_height_in / fig_height

    fig = plt.figure(figsize=(11, fig_height))
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.6, top=gs_top, bottom=gs_bottom,
                          left=0.15, right=0.95)

    tick_step = max(1, n_chunks // 20)

    # row indices, computed once
    row_on_heatmap = n_rate + 1
    row_wave_avail = n_rate + 3
    row_sig_start = n_rate + 5

    # --- rate line plots (incl. neq) ---
    rate_axes = []
    for i, med in enumerate(rate_labels):
        ax = fig.add_subplot(gs[i])
        vals = med_data[med].to_numpy(dtype=float)

        vmin, vmax = np.nanmin(vals), np.nanmax(vals)

        span = vmax - vmin
        pad = span * 0.1 if span > 0 else (abs(vmax) * 0.1 or 1)
        ax.set_ylim(vmin - pad, vmax + pad)

        decimals = 2
        if vmin != vmax:
            while round(vmin, decimals) == round(vmax, decimals) and decimals < 6:
                decimals += 1

        changes = np.where(np.diff(vals) != 0)[0]
        vals[changes] = np.nan
        ax.plot(vals, linewidth=0.8, color='darkorange', drawstyle='steps-post')
        ax.set_ylim(bottom=0)
        unit = 'NE-eq mcg/kg/min' if med == 'neq' else 'units/min' if med in UNIT_DRUGS else 'mcg/kg/min'
        ax.set_ylabel(f'{med}\n({unit})', rotation=0, ha='right', fontsize=7, labelpad=4)
        ax.yaxis.label.set_va('center')
        ax.set_yticks([vmin, vmax])
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter(f'%.{decimals}f'))
        ax.yaxis.set_tick_params(labelsize=5)
        ax.set_xlim(0, n_chunks)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if i == 0:
            ax.set_title('Titration Rates', pad=5)
        if i == n_rate - 1:
            ax.set_xticks(range(0, n_chunks, tick_step))
            ax.set_xticklabels(range(0, n_chunks, tick_step), fontsize=6)
            ax.set_xlabel('Chunk', fontsize=8)
        else:
            ax.set_xticks([])
            ax.set_xticklabels([])
        rate_axes.append(ax)

    # --- consolidated on flags heatmap ---
    on_ax = fig.add_subplot(gs[row_on_heatmap])
    on_ax.imshow(on_matrix, aspect='auto', cmap=ListedColormap(['white', 'steelblue']), vmin=0, vmax=1,
                 interpolation='none')
    on_ax.set_yticks(range(n_on))
    on_ax.set_yticklabels(on_labels, fontsize=7)
    on_ax.set_title('Medication / Category Flags', pad=10)
    on_ax.set_xlim(0, n_chunks)
    on_ax.set_xticks(range(0, n_chunks, tick_step))
    on_ax.set_xticklabels(range(0, n_chunks, tick_step), fontsize=6)
    on_ax.set_xlabel('Chunk', fontsize=8)

    # --- waveform availability heatmap ---
    wave_avail_ax = fig.add_subplot(gs[row_wave_avail])
    avail_matrix = np.array([wave_avail[sig] for sig in all_wave_types])
    wave_avail_ax.imshow(avail_matrix, aspect='auto', cmap='Greys', vmin=0, vmax=1, interpolation='none')
    wave_avail_ax.set_yticks(range(n_wave_types))
    wave_avail_ax.set_yticklabels(all_wave_types, fontsize=8)
    wave_avail_ax.set_title('Waveform Availability (NaN fraction)', pad=10)
    wave_avail_ax.set_xlim(0, n_chunks)
    wave_avail_ax.set_xticks(range(0, n_chunks, tick_step))
    wave_avail_ax.set_xticklabels(range(0, n_chunks, tick_step), fontsize=6)
    wave_avail_ax.set_xlabel('Chunk', fontsize=8)

    # --- signal axes (60 s view of one window) ---
    time_axis = np.arange(chunk_size) / fs
    sig_axes = []
    for j, sig in enumerate(waves):
        ax = fig.add_subplot(gs[row_sig_start + j])
        if j == 0:
            ax.set_title('Waveform Chunk', pad=5)
        line, = ax.plot(time_axis, waves[sig][0], linewidth=0.5, color='steelblue')
        unit = SIG_UNITS.get(sig, '')
        ylabel = f'{sig}\n({unit})' if unit else sig
        ax.set_ylabel(ylabel, rotation=0, ha='right', fontsize=7, labelpad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if j == n_sigs - 1:
            ax.set_xlabel('Time (s)', fontsize=7)
            ax.set_xlim(0, 60)
            ax.set_xticks(range(0, 61, 10))
            ax.set_xticklabels(range(0, 61, 10), fontsize=6)
        else:
            ax.set_xticks([])
            ax.spines['bottom'].set_visible(False)
        sig_axes.append((ax, line, sig))

    ref_pos = rate_axes[0].get_position() if rate_axes else on_ax.get_position()
    slider_ax = fig.add_axes([ref_pos.x0, slider_bottom_frac, ref_pos.width, slider_height_frac])
    slider = Slider(slider_ax, 'Chunk', 0, n_chunks - 1, valinit=0, valstep=1)
    fig._slider = slider                                    # the widget only responds while something references it

    all_axes = rate_axes + [on_ax, wave_avail_ax]
    vlines = [ax.axvline(0, color='blue', linewidth=1, alpha=0.5) for ax in all_axes]

    # center title over the plot area (gs left=0.15, right=0.95)
    fig.text(0.55, 1.0, f"Subject {attrs['subject_id']}, record {attrs['record_id']}", ha='center', va='top',
             fontsize=11, fontweight='bold', transform=fig.transFigure)

    def update(val):
        chunk_id = int(slider.val)
        for vl in vlines:
            vl.set_xdata([chunk_id, chunk_id])
        start = pd.Timestamp(attrs['start_time']) + pd.Timedelta(seconds=60 * chunk_id)
        if sig_axes:
            sig_axes[0][0].set_title(f'Waveform Chunk {chunk_id} ({start:%Y-%m-%d %H:%M:%S})', pad=5)
        for ax, line, sig in sig_axes:
            line.set_ydata(waves[sig][chunk_id])
            ax.relim()
            ax.autoscale_view()
            ax.set_xlim(0, 60)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == 'right':
            slider.set_val(min(n_chunks - 1, int(slider.val) + window))
        elif event.key == 'left':
            slider.set_val(max(0, int(slider.val) - window))

    slider.on_changed(update)
    fig.canvas.mpl_connect('key_press_event', on_key)
    update(0)
    return fig

