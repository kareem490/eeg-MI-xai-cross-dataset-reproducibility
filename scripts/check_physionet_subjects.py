"""Checks the PhysioNet subjects that are often excluded in the literature.

Subjects 38, 88, 89, 92, 100 and 104 are commonly excluded from the PhysioNet motor
imagery dataset, and Shuqfa et al. (2024, Data in Brief 54, 110181) flag 88, 89, 92,
100, 104 and 106. The check has three parts:

1. Every included subject: trials per class, signal standard deviation, LOSO and
   zero-shot balanced accuracy, and the mu-band lateralization of its ERD, with the
   rank of the flagged subjects among all included subjects.
2. The raw left/right hand imagery runs (R04, R08, R12) of the flagged subjects that
   are included, with subject 1 as a reference: sampling rate, length, cues per
   class, cue and rest durations, cue interval and whether every analysis window
   fits inside the recording.
3. Subject 89: the T0/T1/T2 annotations of R04, R08 and R12 read byte by byte from
   the EDF+ annotation channel (which MNE and MOABB read) and from PhysioNet's
   separate .edf.event files (WFDB annotation format), compared label by label.
   Run R04 of subjects 1 and 38 serves as the reference.

The raw files are downloaded from PhysioNet into --raw-dir when they are missing and
are verified against PhysioNet's SHA256SUMS.txt.
"""

import hashlib
import re
import urllib.request
from pathlib import Path

from _cli import configure, make_parser

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
FLAGGED = [38, 88, 89, 92, 100, 104, 106]
RAW_SUBJECTS = [1, 38, 89, 104, 106]
IMAGERY_RUNS = [4, 8, 12]
ANNOTATION_SUBJECT = 89
ANNOTATION_REFERENCES = [(1, 4), (38, 4)]
CODES = ["T0", "T1", "T2"]


def fetch(raw_dir: Path, name: str, checksums: dict) -> Path:
    """Downloads one file of the dataset unless present and verifies its SHA-256 checksum."""
    subject = name[:4]
    path = raw_dir / name
    if not path.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/{subject}/{name}", path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != checksums[f"{subject}/{name}"]:
        raise ValueError(f"{path} does not match PhysioNet's SHA256SUMS.txt.")
    return path


def read_checksums(raw_dir: Path) -> dict:
    path = raw_dir / "SHA256SUMS.txt"
    if not path.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/SHA256SUMS.txt", path)
    pairs = (line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())
    return {name.strip(): digest for digest, name in pairs}


def edf_scaling(path: Path, labels: list) -> tuple:
    """Physical unit and least significant bit of the given channels, from the EDF header."""
    import numpy as np

    with open(path, "rb") as f:
        ns = int(f.read(256)[252:256])
        header = f.read(256 * ns)

    def field(offset: int, width: int) -> list:
        return [header[offset + i * width: offset + (i + 1) * width].decode().strip() for i in range(ns)]

    names = [n.strip(".").upper() for n in field(0, 16)]
    base = 96 * ns
    units = field(base, 8)
    pmin, pmax = (np.array(field(base + k * ns * 8, 8), dtype=float) for k in (1, 2))
    dmin, dmax = (np.array(field(base + k * ns * 8, 8), dtype=float) for k in (3, 4))
    idx = [names.index(c.upper()) for c in labels]
    lsb = sorted({round(float((pmax[i] - pmin[i]) / (dmax[i] - dmin[i])), 6) for i in idx})
    return ",".join(sorted({units[i] for i in idx})), ",".join(map(str, lsb))


def edf_annotations(path: Path):
    """Annotations of the EDF+ annotation channel, parsed from the bytes (time-keeping TALs skipped)."""
    import numpy as np
    import pandas as pd

    b = path.read_bytes()
    header_bytes, n_records = int(b[184:192]), int(b[236:244])
    record_s, ns = float(b[244:252]), int(b[252:256])
    labels = [b[256 + 16 * k: 256 + 16 * (k + 1)].decode("latin1").strip() for k in range(ns)]
    offset = 256 + ns * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
    samples = [int(b[offset + 8 * k: offset + 8 * (k + 1)]) for k in range(ns)]
    channel = labels.index("EDF Annotations")
    record_bytes, start = 2 * sum(samples), 2 * sum(samples[:channel])
    rows = []
    for r in range(n_records):
        first = header_bytes + r * record_bytes + start
        for tal in b[first: first + 2 * samples[channel]].split(b"\x00"):
            if not tal:
                continue
            parts = tal.split(b"\x14")
            time = parts[0].split(b"\x15")
            for text in parts[1:]:
                if text:
                    rows.append({"onset": float(time[0]), "duration": float(time[1]) if len(time) > 1 else np.nan,
                                 "code": text.decode("latin1")})
    return pd.DataFrame(rows), n_records * record_s


def event_annotations(path: Path):
    """Labelled annotations of a WFDB annotation file (MIT format): time increments in samples at the
    time resolution stored in the file, label and duration in an aux string such as 'T1 duration: 4.1'."""
    import pandas as pd

    b = path.read_bytes()
    rows, sample, i, resolution = [], 0, 0, None
    while i + 1 < len(b):
        word = b[i] | (b[i + 1] << 8)
        i += 2
        code, value = word >> 10, word & 0x3FF
        if code == 0 and value == 0:
            break
        if code == 59:
            interval = ((b[i] | (b[i + 1] << 8)) << 16) | (b[i + 2] | (b[i + 3] << 8))
            sample += interval - (1 << 32) if interval >= 1 << 31 else interval
            i += 4
        elif code == 63:
            text = b[i: i + value].decode("latin1").rstrip("\x00")
            i += value + (value & 1)
            rows[-1]["aux"] = text
            if text.startswith("## time resolution:"):
                resolution = float(text.split(":")[1])
        elif code not in (60, 61, 62):
            sample += value
            rows.append({"sample": sample, "aux": ""})
    rows = [r for r in rows if r["aux"][:2] in CODES]
    return pd.DataFrame({"onset": [r["sample"] / resolution for r in rows],
                         "duration": [float(re.search(r"duration:\s*([\d.]+)", r["aux"])[1]) for r in rows],
                         "code": [r["aux"][:2] for r in rows]})


def main(argv=None):
    parser = make_parser(__doc__, datasets=False)
    parser.add_argument("--raw-dir", help="Folder of the raw PhysioNet files (default: <data>/physionet_raw).")
    args = parser.parse_args(argv)
    configure(args)
    import mne
    import numpy as np
    import pandas as pd

    from src import config as cfg
    from src.data import load_dataset
    from src.io_utils import write_csv

    mne.set_log_level("ERROR")
    out_dir = cfg.RESULTS_DIR / "supplementary"
    raw_dir = Path(args.raw_dir) if args.raw_dir else cfg.DATA_DIR / "physionet_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    checksums = read_checksums(raw_dir)

    def span(values, digits: int = 2) -> str:
        values = np.asarray(values, dtype=float)
        if len(values) == 0:
            return ""
        lo, hi = np.round(values.min(), digits), np.round(values.max(), digits)
        return f"{lo:.{digits}f}" if lo == hi else f"{lo:.{digits}f}-{hi:.{digits}f}"

    # 1. included subjects
    ds = load_dataset("Physionet")
    ids = ds.subject_list
    table = pd.DataFrame(index=pd.Index(ids, name="subject"))
    table["trials"] = [int((ds.subjects == s).sum()) for s in ids]
    table["left"] = [int(((ds.subjects == s) & (ds.y == 0)).sum()) for s in ids]
    table["right"] = [int(((ds.subjects == s) & (ds.y == 1)).sum()) for s in ids]
    table["sd_uV"] = [float(ds.X[ds.subjects == s].std() * 1e6) for s in ids]
    loso = pd.read_csv(cfg.RESULTS_DIR / "loso" / "loso_subject_seed_metrics.csv")
    loso = loso[loso["dataset"] == "Physionet"].groupby("subject")["balanced_accuracy"]
    table["loso_bacc"] = loso.mean()
    table["loso_above_chance"] = loso.apply(lambda v: f"{int((v > 0.5).sum())}/{len(v)}")
    transfer = pd.read_csv(cfg.RESULTS_DIR / "transfer" / "subject_replicate_metrics.csv")
    transfer = transfer[(transfer["target"] == "Physionet") & (transfer["analysis"] == cfg.PRIMARY_ANALYSIS)]
    transfer = transfer.groupby("subject")["balanced_accuracy"]
    table["transfer_bacc"] = transfer.mean()
    table["transfer_above_chance"] = transfer.apply(lambda v: f"{int((v > 0.5).sum())}/{len(v)}")
    erd = pd.read_csv(cfg.RESULTS_DIR / "erd" / "erd_subject_class.csv")
    erd = erd[(erd["dataset"] == "Physionet") & (erd["band"] == "mu") & erd["channel"].isin(["C3", "C4"])]
    asym = erd.pivot_table(index=["subject", "class"], columns="channel", values="erd_percent")
    asym = (asym["C4"] - asym["C3"]).unstack("class")
    table["mu_lateralization"] = asym[0] - asym[1]
    for col in ("sd_uV", "loso_bacc", "transfer_bacc", "mu_lateralization"):
        table[f"{col}_rank"] = table[col].rank().astype(int)
    table["flagged"] = table.index.isin(FLAGGED)
    write_csv(table.reset_index(), out_dir / "physionet_subjects.csv")

    manifest = pd.read_csv(cfg.EXCLUSION_DIR / "Physionet.csv")
    missing = sorted(set(range(1, 110)) - set(ids))
    print(f"Included subjects: {len(ids)} of 109; not included: {missing}")
    for s in missing:
        print(f"  {s}: {'; '.join(manifest.loc[manifest['subject'] == s, 'reason'].unique())}")
    print(f"Subjects below chance in both LOSO and transfer: "
          f"{int(((table['loso_bacc'] < 0.5) & (table['transfer_bacc'] < 0.5)).sum())}")
    print(table.loc[table["flagged"]].round(3).to_string())

    # 2. raw imagery runs
    rows = []
    for subject in RAW_SUBJECTS:
        for run in IMAGERY_RUNS:
            path = fetch(raw_dir, f"S{subject:03d}R{run:02d}.edf", checksums)
            raw = mne.io.read_raw_edf(path, preload=True)
            sfreq = raw.info["sfreq"]
            length = raw.n_times / sfreq
            desc, onset = np.asarray(raw.annotations.description), np.asarray(raw.annotations.onset)
            duration = np.asarray(raw.annotations.duration)
            task, rest = np.isin(desc, ["T1", "T2"]), desc == "T0"
            fits = (onset[task] + cfg.BASELINE_TMIN >= 0) & (onset[task] + cfg.EPOCH_TMAX <= length)
            units, lsb = edf_scaling(path, cfg.HARMONIZED_CHANNELS)
            names = [c.strip(".").upper() for c in raw.ch_names]
            picks = [raw.ch_names[names.index(c.upper())] for c in cfg.HARMONIZED_CHANNELS]
            signal = raw.copy().pick(picks).set_eeg_reference("average")
            signal = signal.filter(cfg.FILTER_L_FREQ, cfg.FILTER_H_FREQ).get_data()
            rows.append({"subject": subject, "run": run, "sfreq": sfreq, "length_s": round(length, 2),
                         "rest": int(rest.sum()), "left": int((desc == "T1").sum()),
                         "right": int((desc == "T2").sum()), "task_s": span(duration[task], 3),
                         "rest_s": span(duration[rest], 3), "cue_interval_s": span(np.diff(onset[task])),
                         "consecutive_rest": int(np.sum((desc[:-1] == "T0") & (desc[1:] == "T0"))),
                         "windows_fit": f"{int(fits.sum())}/{int(task.sum())}", "unit": units, "lsb": lsb,
                         "sd_uV": round(float(signal.std() * 1e6), 2)})
    runs = pd.DataFrame(rows)
    write_csv(runs, out_dir / "physionet_raw_runs.csv")
    print("\n" + runs.to_string(index=False))

    # 3. annotations of subject 89
    tolerance = 0.5 / cfg.SAMPLING_RATE

    def describe(t: pd.DataFrame) -> dict:
        cue, rest = t[t["code"].isin(["T1", "T2"])], t[t["code"] == "T0"]
        return {"annotations": len(t), **{c: int((t["code"] == c).sum()) for c in CODES},
                "first_cue_s": round(float(cue["onset"].iloc[0]), 2) if len(cue) else np.nan,
                "cue_every_s": span(np.diff(cue["onset"])), "cue_duration_s": span(cue["duration"]),
                "rest_duration_s": span(rest["duration"])}

    def matched(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
        return np.array([bool(((b["code"] == r.code) & (np.abs(b["onset"] - r.onset) < tolerance)
                               & np.isclose(b["duration"], r.duration)).any()) for r in a.itertuples()])

    def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
        return len(a) == len(b) and bool((a["code"].to_numpy() == b["code"].to_numpy()).all()
                                         and np.allclose(a["onset"], b["onset"])
                                         and np.allclose(a["duration"], b["duration"]))

    table, comparison = [], []
    for subject, run in [(ANNOTATION_SUBJECT, r) for r in IMAGERY_RUNS] + ANNOTATION_REFERENCES:
        edf_path = fetch(raw_dir, f"S{subject:03d}R{run:02d}.edf", checksums)
        event_path = fetch(raw_dir, f"S{subject:03d}R{run:02d}.edf.event", checksums)
        edf, length = edf_annotations(edf_path)
        event = event_annotations(event_path)
        table.append({"subject": subject, "run": run, "source": "EDF+", **describe(edf), "length_s": length})
        table.append({"subject": subject, "run": run, "source": ".event", **describe(event), "length_s": np.nan})
        a = mne.io.read_raw_edf(edf_path).annotations
        mne_frame = pd.DataFrame({"onset": np.asarray(a.onset), "duration": np.asarray(a.duration),
                                  "code": np.asarray(a.description)})
        missing = edf[~matched(edf, event)]["code"].value_counts()
        comparison.append({
            "subject": subject, "run": run,
            "event_found_in_edf": f"{int(matched(event, edf).sum())}/{len(event)}",
            "edf_missing_in_event": int(missing.sum()),
            **{f"edf_missing_in_event_{c}": int(missing.get(c, 0)) for c in CODES},
            "missing_onsets_s": span(edf[~matched(edf, event)]["onset"]),
            "mne_equals_bytes": same(edf, mne_frame),
            "event_sha256": hashlib.sha256(event_path.read_bytes()).hexdigest()[:12]})
    table, comparison = pd.DataFrame(table), pd.DataFrame(comparison)
    write_csv(table, out_dir / "physionet_s89_annotations.csv")
    write_csv(comparison, out_dir / "physionet_s89_annotation_comparison.csv")
    print("\n" + table.to_string(index=False))
    print("\n" + comparison.to_string(index=False))
    print(f"\nPhysioNet checks written to {out_dir}")


if __name__ == "__main__":
    main()
