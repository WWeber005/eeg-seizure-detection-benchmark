#Convert BIDS *_events.tsv to the TUSZ-style *_eeg.csv expected by preprocess_TUHEEGSeizure.py
#
# Usage (from the ESL directory):
#   python convert_bids_to_tusz.py <path/to/bids/dataset> [output_dir]
#
# Pass output_dir to convert a read-only dataset without copying the EDF files.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1]).resolve()
out_root = Path(sys.argv[2]) if len(sys.argv) > 2 else None

for tsv in sorted(root.rglob("*_events.tsv")):
    ev = pd.read_csv(tsv, sep="\t")
    label = ev["eventType"].astype(str).str.lower()

    csv = pd.DataFrame({
        "channel": "TERM",
        "start_time": ev["onset"],
        "stop_time": ev["onset"] + ev["duration"],
        # sz, sz-foc, sz-gen... -> seiz (the ESL script only checks endswith("sz"))
        "label": np.where(label.str.startswith("sz"), "seiz", "bckg"),
        "confidence": 1.0,
    })
    eeg_stem = tsv.name.removesuffix("_events.tsv") + "_eeg"
    csv_path = tsv.with_name(eeg_stem + ".csv")
    if out_root is not None:
        out_dir = out_root / tsv.parent.relative_to(root)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / csv_path.name
        edf_path = tsv.with_name(eeg_stem + ".edf")
        edf_link = out_dir / edf_path.name
        if edf_path.is_file():
            try:
                edf_link.symlink_to(edf_path)
            except FileExistsError:
                if not edf_link.is_symlink() or edf_link.resolve() != edf_path.resolve():
                    raise
    csv.to_csv(csv_path, index=False)
    print(tsv.name, "->", (csv["label"] == "seiz").sum(), "seizures")
