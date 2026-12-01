"""Read MIMIC-IV Waveform Database records and write them as resampled HDF5 files.

Records are read from PhysioNet with wfdb, or from a local copy of the dataset's `waves` folder.

    extract_metadata        list the records with their timing, segments and samples per channel of interest
    write_record_h5         stream one record segment by segment (stream_waveform_chunks), keep one source signal per
                            channel of interest (COI_MAP), resample it to TARGET_FS and write one dataset per channel,
                            one HDF5 chunk per window
"""

import json
import wfdb
import os
import numpy as np
import pandas as pd
import datetime

import h5py
import resampy
from pathlib import Path

# MIMIC-IV layout signal presence counts (marked present in the record segments may be NaN)
# {'II': 198, 'PLETH': 196, 'I': 70, 'III': 80, 'V': 182, 'AVR': 182, 'RESP': 199, 'ABP': 58, 'CVP': 30, 
#  'PAP': 18, 'CO2': 1, 'ECG #0': 28, 'ECG #0+': 28, 'ECG #0++': 28, 'ECG #0+++': 28, 'AO': 4, 'AVF': 12, 
#  'AVL': 11, 'ART': 14, 'MCL': 4, 'UVP': 1, 'III+': 1, 'PLTHPR': 1, 'ICP': 7, 'V2': 3, 'V5': 3, 'P': 1, 'UAP': 2, 'FAP': 1}

# Channels of interest
COI_MAP = {
    'ABP': 'ABP',
    'ART': 'ABP',
    'CVP': 'CVP',
    'PAP': 'PAP',
    'PLETH': 'PLETH',
    'PLTHPR': 'PLETH',
    'I': 'I',
    'II': 'II',
    'III': 'III',
    'V': 'V',
    'AVR': 'AVR',
    'RESP': 'RESP'
    }

COI = list(dict.fromkeys(COI_MAP.values()))  # one per normalized channel name
TARGET_FS = 125

def build_signal_map(coi):
    """Channel -> column index in the written arrays, in `coi` order (e.g. {'PLETH': 0, 'II': 1, 'ABP': 2})."""
    return {ch: i for i, ch in enumerate(coi)}

def normalize_channel(name):
    """WFDB signal name -> normalized channel of COI_MAP (e.g. 'ART' -> 'ABP'); None when it is not a channel of interest."""
    return COI_MAP.get(name.upper())

def nan_fraction(x):
    """Fraction of NaN samples in `x` (1.0 for an empty array)."""
    return float(np.isnan(x).mean()) if len(x) else 1.0


def record_dir_for(subject_dir, record_id, download_path=None):
    """Directory of one record: its PhysioNet path (subject_dir/record_id), or the same path under download_path for a
    local copy of the `waves` folder.
    """
    rel = subject_dir.rstrip('/') + '/' + str(record_id)
    return rel if not download_path else os.path.join(download_path, rel.split('/waves/', 1)[1])


def read_header(name, record_dir, local=False):
    """WFDB header of the record or segment `name`, from PhysioNet (pn_dir) or from a local folder when local=True."""
    return wfdb.rdheader(os.path.join(record_dir, name)) if local else wfdb.rdheader(name, pn_dir=record_dir)


def read_record(name, record_dir, local=False, **kwargs):
    """WFDB record or segment `name`, from PhysioNet or from a local folder when local=True; kwargs go to wfdb.rdrecord."""
    return wfdb.rdrecord(os.path.join(record_dir, name), **kwargs) if local else wfdb.rdrecord(name, pn_dir=record_dir, **kwargs)


def _local_subjects(download_path):
    """Subject folders of a local `waves` copy in the form wfdb.get_record_list gives for PhysioNet: 'waves/p100/p10014354/'."""
    root = Path(download_path)
    return [f"waves/{group.name}/{subject.name}/" for group in sorted(root.iterdir()) if group.is_dir()
            for subject in sorted(group.iterdir()) if subject.is_dir()]


def _local_records(download_path, subject):
    """Record folders of one subject in the form wfdb.get_record_list gives: '81739927/81739927'."""
    folder = Path(download_path) / subject.split('/', 1)[1]
    return [f"{d.name}/{d.name}" for d in sorted(folder.iterdir()) if d.is_dir()]


def extract_metadata(data_path='mimic4wdb/0.1.0', save_dir=None, download_path=None):
    """Metadata of the waveform records whose layout has the required channels. Read from PhysioNet, or from a local copy
    of the dataset's `waves` folder when download_path is given (the table is the same either way: subject_dir keeps
    its PhysioNet form)."""
    local = bool(download_path)
    subject_lst = _local_subjects(download_path) if local else wfdb.get_record_list(data_path)
    rows = []
    n_records = 0
    for subject in subject_lst:
        subject_dir = os.path.join(data_path, subject)
        record_lst = _local_records(download_path, subject) if local else wfdb.get_record_list(subject_dir)
        for record in record_lst:
            n_records += 1
            if n_records % 20 == 0:
                print(f"Processed {n_records} records ({len(rows)} kept)")
            record = record.split('/')[0]
            record_dir = record_dir_for(subject_dir, record, download_path)
            master_header = read_header(record, record_dir, local)
            record_name = master_header.record_name
            fs = master_header.fs
            n_seg = master_header.n_seg
            counter_freq = master_header.counter_freq
            start_time = datetime.datetime.combine(master_header.base_date, master_header.base_time)
            sig_len = master_header.sig_len
            comments = master_header.comments

            subject_id = subject.rstrip('/').split('/')[-1][1:]
            hadm_id = None
            for comment in comments or []:
                if comment.startswith('subject_id'):
                    subject_id = comment.split(' ')[-1]
                elif comment.startswith('hadm_id'):
                    hadm_id = comment.split(' ')[-1]

            segments = master_header.seg_name
            segment_lens = master_header.seg_len

            # per-record sample counts of every channel of interest (normalized names of COI_MAP)
            counts = {ch: 0 for ch in COI}
            for j, segment in enumerate(segments):
                if j == 0 or segment == '~':
                    continue
                try:
                    segment_header = read_header(segment, record_dir, local)
                    sig_names = segment_header.sig_name
                    if not sig_names:
                        continue
                except Exception:
                    continue

                seg_len = segment_lens[j]
                # count each channel once per segment, even if several names map to it
                for ch in {normalize_channel(name) for name in sig_names} - {None}:
                    counts[ch] += seg_len

            rows.append({
                'subject_dir': subject_dir,
                'record_id': int(record_name),
                'subject_id': int(subject_id),
                'hadm_id': int(hadm_id) if hadm_id is not None else None,
                'fs': fs,
                'counter_freq': counter_freq,
                'n_seg': n_seg,
                'sig_len': sig_len,
                'start_record': start_time,
                'end_record': start_time + datetime.timedelta(seconds=sig_len/fs),
                **{f'{ch}_len': counts[ch] for ch in COI},
                # master header segment list as JSON text (CSV friendly), used to stream the waveforms
                'seg_name': json.dumps(list(segments)),
                'seg_len': json.dumps([int(n) for n in segment_lens]),
            })

    result = pd.DataFrame(rows)

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(save_dir / 'physionet_meta.csv', index=False)

    return result

def pick_source_columns(signals, signal_names, signal_map):
    """Choose one source signal per channel in signal_map.

    When several names in a segment map to the same normalized channel (ABP and ART, PLETH and PLTHPR), keep the
    column with the smallest fraction of NaN samples (the first one on a tie).
    signals: list of 1-D arrays, one per name in signal_names (lengths may differ).
    Returns {channel: index in signal_names}.
    """
    chosen = {}
    for idx, name in enumerate(signal_names):
        ch = normalize_channel(name)
        if ch in signal_map and (ch not in chosen or nan_fraction(signals[idx]) < nan_fraction(signals[chosen[ch]])):
            chosen[ch] = idx
    return chosen

def resample_signal(x, original_fs, target_fs, target_len):
    """
    Resample a 1-D signal from original_fs to target_fs, trimmed / NaN-padded to target_len.
    Missing (NaN) samples are interpolated through for the resampling filter, then set
    back to NaN so gaps stay where they were.
    """
    y_out = np.full(target_len, np.nan, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    nan = np.isnan(x)
    if len(x) == 0 or nan.all():
        return y_out
    if original_fs == target_fs:
        y = x
    else:
        if nan.any():
            idx = np.arange(len(x))
            x = np.interp(idx, idx[~nan], x[~nan])
        y = resampy.resample(x, original_fs, target_fs)
        if nan.any():
            src = np.minimum((np.arange(len(y)) * original_fs / target_fs).astype(int), len(nan) - 1)
            y = np.where(nan[src], np.nan, y)
    m = min(len(y), target_len)
    y_out[:m] = y[:m]
    return y_out

def align_signals(signals, signal_names, signal_fs, signal_map, target_fs=TARGET_FS, target_len=None):
    """
    Pick one source signal per channel in signal_map (see pick_source_columns), resample each
    from its own native rate to target_fs, and stack them in signal_map order.
    signals: list of 1-D arrays (wfdb e_p_signal), signal_fs: native rate of each signal.
    Channels missing from the segment stay NaN.
    Returns:
        aligned_data: (target_len, n_signals) float32 array
    """
    picked = pick_source_columns(signals, signal_names, signal_map)
    if target_len is None:
        idx0 = next(iter(picked.values()))
        target_len = int(round(len(signals[idx0]) / signal_fs[idx0] * target_fs))
    aligned_data = np.full((target_len, len(signal_map)), np.nan, dtype=np.float32)
    for ch, idx in picked.items():
        aligned_data[:, signal_map[ch]] = resample_signal(signals[idx], signal_fs[idx], target_fs, target_len)
    return aligned_data


def stream_waveform_chunks(seg_names, seg_lens, record_dir, source_fs, signal_map, chunk_size, target_fs=TARGET_FS, local=False):
    """
    Stream one chunk_size chunk of waveform data at a time, resampled to target_fs.
    seg_names / seg_lens: the segment list of the master header (the first entry is the layout segment).
    record_dir: the recording's PhysioNet directory, or its local folder when local=True.
    Gap segments ('~') and unreadable segments become NaN. Each segment's length on the
    target timeline comes from cumulative positions, so rounding never drifts.

    Yield:
    chunk_id: chunk identifier (chunk i starts i * chunk_size samples after the record start)
    chunk_data: (chunk_size, n_signals) float32 array
    """

    buffer = []
    chunk_id = 0
    n_signals = len(signal_map)
    native_pos = target_pos = 0
    for seg_name, seg_len in zip(seg_names[1:], seg_lens[1:]):
        native_pos += seg_len
        target_end = int(round(native_pos / source_fs * target_fs))
        target_len = target_end - target_pos
        target_pos = target_end
        if target_len <= 0:
            continue

        data = None
        if seg_name != '~':
            try:
                # smooth_frames=False keeps every signal at its own rate (rec.e_p_signal);
                # the default would average each signal down to the base frame rate
                rec = read_record(seg_name, record_dir, local, smooth_frames=False)
                signal_fs = [rec.fs * (spf or 1) for spf in rec.samps_per_frame]
                data = align_signals(rec.e_p_signal, rec.sig_name, signal_fs, signal_map, target_fs, target_len)
            except Exception as e:
                print(f'  segment {seg_name} unreadable ({e}); filled with NaN')
        if data is None:
            data = np.full((target_len, n_signals), np.nan, dtype=np.float32)
        buffer.append(data)

        total_buffered = sum(s.shape[0] for s in buffer)
        while total_buffered >= chunk_size:
            concat = np.vstack(buffer)
            yield chunk_id, concat[:chunk_size, :]

            remaining = concat[chunk_size:, :]
            buffer = [remaining] if remaining.shape[0] > 0 else []
            total_buffered = remaining.shape[0]
            chunk_id += 1

    # Final partial chunk — pad to chunk_size
    if buffer and buffer[0].shape[0] > 0:
        remaining = np.vstack(buffer)
        pad = np.full((chunk_size - remaining.shape[0], remaining.shape[1]), np.nan, dtype=np.float32)
        yield chunk_id, np.vstack([remaining, pad])


def write_record_h5(h5_path, record_dir, fs, sig_len, seg_names, seg_lens,
                    coi=COI,
                    window_sec=60,
                    target_fs=TARGET_FS,
                    attrs=None,
                    local=False):
    """Write one recording to h5_path and return (number of windows (chunks), channels written, in `coi` order).
    The file holds one float32 dataset per channel of `coi` that has a non-NaN sample anywhere in the recording (NaN where
    missing). Which windows are usable is decided later from the h5 file (dataset.dataset.h5_validation).

    fs, sig_len, seg_names, seg_lens: from the PhysioNet metadata table (fs and sig_len of the master header and its
    segment list). attrs: extra file attributes (e.g. record_id, subject_id, hadm_id, start_time).
    record_dir: the recording's PhysioNet directory, or its local folder when local=True (see record_dir_for).
    """
    h5_path = Path(h5_path)

    chunk_size = int(round(window_sec * target_fs))
    n_chunks = int(np.ceil(round(sig_len / fs * target_fs) / chunk_size))
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    dsets = {}
    with h5py.File(h5_path, 'w') as f:
        for chunk_id, data in stream_waveform_chunks(seg_names, seg_lens, record_dir, fs, build_signal_map(coi),
                                                     chunk_size, target_fs, local):
            for c, ch in enumerate(coi):
                if not np.isfinite(data[:, c]).any():
                    continue
                if ch not in dsets:
                    dsets[ch] = f.create_dataset(ch, shape=(n_chunks * chunk_size,), dtype='float32',
                                                 chunks=(chunk_size,), compression='gzip', compression_opts=4,
                                                 shuffle=True, fillvalue=np.nan)
                dsets[ch][chunk_id * chunk_size:(chunk_id + 1) * chunk_size] = data[:, c]
        for key, value in (attrs or {}).items():
            f.attrs[key] = value
        f.attrs.update(fs=target_fs, window_sec=window_sec, n_chunks=n_chunks)
    return n_chunks, [ch for ch in coi if ch in dsets]
