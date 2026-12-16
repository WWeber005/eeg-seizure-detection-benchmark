"""Persistent recording cache for the unchanged EDF/TSV preprocessing."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from uuid import uuid4

import numpy as np

from splits import subject_for


CACHE_VERSION = 1
SPLITS = ("train", "val")
SEGMENTS = ("sz", "non_sz", "mixed")
PREPROCESS_KEYS = ("high_pass", "low_pass", "notch", "sampling_rate", "active",
                   "reference", "block_size")


def json_bytes(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode("utf-8")


def fingerprint(data):
    return hashlib.sha256(json_bytes(data)).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def atomic_file(path, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.",
                            delete=False, **({"encoding": "utf-8", "newline": ""}
                                             if mode == "w" else {})) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as handle:
        handle.write(json_bytes(data) + b"\n")


@contextmanager
def exclusive_writer(lock_path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another writer holds {lock_path}") from exc
        yield


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def peak_rss_mib(who=resource.RUSAGE_SELF):
    rss = resource.getrusage(who).ru_maxrss
    return rss / (1024 ** 2 if sys.platform == "darwin" else 1024)


def preprocessing_config(config):
    return {key: config[key] for key in PREPROCESS_KEYS}


def source_identity(record_id):
    from preprocess import events_path

    def identify(path):
        path = path.resolve(strict=True)
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    if not record_id.endswith("_eeg.edf"):
        raise ValueError("expected a BIDS *_eeg.edf recording")
    tsv = events_path(record_id)
    return {"edf": identify(Path(record_id)),
            "tsv": {**identify(tsv), "sha256": file_digest(tsv)}}


def validate_splits(splits):
    seen_files = {}
    seen_patients = {}
    for split in SPLITS + (("test",) if "test" in splits else ()):
        if not splits[split]:
            raise ValueError(f"The {split} split must contain EDF files")
        for record_id in splits[split]:
            path = Path(record_id)
            canonical = path.resolve()
            if canonical in seen_files:
                raise ValueError(f"Recording {record_id} occurs more than once "
                                 f"({seen_files[canonical]}, {split})")
            seen_files[canonical] = split
            patient = path.name.split("_")[0]
            folder_subjects = {part for part in canonical.parts[:-1] if part.startswith("sub-")}
            for identifier in folder_subjects | {patient, subject_for(record_id)}:
                previous = seen_patients.setdefault(identifier, split)
                if previous != split:
                    raise ValueError(f"Patient {identifier} occurs in both {previous} and {split}")


def record_digest(metadata):
    # Concurrent readers can keep using an older generation with the same contents.
    arrays = {name: {k: v for k, v in info.items() if k != "mtime_ns"}
              for name, info in metadata["arrays"].items()}
    return fingerprint({**metadata, "arrays": arrays})


def record_metadata(root, entry, verify):
    directory = root / entry["directory"]
    metadata = read_json(directory / "record.json")
    if (metadata["record_id"] != entry["record_id"]
            or record_digest(metadata) != entry["digest"]):
        raise ValueError("record metadata does not match its manifest entry")

    for name in ("eeg", "targets"):
        path = directory / f"{name}.npy"
        info = metadata["arrays"][name]
        stat = path.stat()
        if stat.st_size != info["size"]:
            raise ValueError(f"invalid size for {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (array.shape != tuple(info["shape"]) or array.dtype.str != info["dtype"]
                or array.offset + array.nbytes != stat.st_size):
            raise ValueError(f"invalid array header for {path}")
        if (verify or stat.st_mtime_ns != info["mtime_ns"]) and file_digest(path) != info["sha256"]:
            raise ValueError(f"checksum mismatch for {path}")
    return metadata, directory


def cache_recording(root, scheme, record_id, source, force=False, verify=False):
    from preprocess import preprocess_edf

    scheme_id = fingerprint(scheme)
    key = fingerprint({"preprocessing": scheme_id, "record_id": record_id, "source": source})
    record_dir = root / "records" / key
    pointer = record_dir / "current.json"
    if not force:
        try:
            entry = read_json(pointer)
            metadata, _ = record_metadata(root, entry, verify)
            if (entry["record_id"] != record_id or metadata["scheme_id"] != scheme_id
                    or metadata["source"] != source):
                raise ValueError("cache entry refers to a different source or configuration")
            return entry, True, peak_rss_mib()
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError) as exc:
            print(f"Rebuilding {record_id}: {exc}", file=sys.stderr, flush=True)

    config = scheme["config"]
    _, recording = preprocess_edf(record_id, config["high_pass"], config["low_pass"],
                                  config["notch"], config["sampling_rate"], config["active"],
                                  config["reference"], config["block_size"])
    if source_identity(record_id) != source:
        raise ValueError("EDF or TSV changed during preprocessing")

    record_dir.mkdir(parents=True, exist_ok=True)
    generation = record_dir / uuid4().hex
    with TemporaryDirectory(dir=record_dir, prefix=".staging-") as temporary:
        staging = Path(temporary)
        arrays = {}
        for name in ("eeg", "targets"):
            array = recording[name]
            path = staging / f"{name}.npy"
            with path.open("wb") as handle:
                np.save(handle, array, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            stat = path.stat()
            arrays[name] = {"shape": list(array.shape), "dtype": array.dtype.str,
                            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                            "sha256": file_digest(path)}
        metadata = {
            "record_id": record_id, "patient": recording["patient"], "scheme_id": scheme_id,
            "source": source, "preprocessing": scheme, "sampling_rate": config["sampling_rate"],
            "arrays": arrays,
            "indices": {category: [[r.start, r.stop, r.step] for r in recording["indices"][category]]
                        for category in SEGMENTS},
        }
        write_json(staging / "record.json", metadata)
        staging.rename(generation)
    entry = {"record_id": record_id, "digest": record_digest(metadata),
             "directory": generation.relative_to(root).as_posix()}
    write_json(pointer, entry)
    return entry, False, peak_rss_mib()


def split_identity(entries):
    return fingerprint([[entry["record_id"], entry["digest"]] for entry in entries])


def publish_manifests(root, scheme, entries, membership):
    split_manifests = {}
    for split, records in entries.items():
        payload = {"split": split, "entries": records}
        digest = fingerprint(payload)
        path = f"manifests/{split}-{digest}.json"
        write_json(root / path, payload)
        split_manifests[split] = {"path": path, "manifest_digest": digest,
                                  "identity": split_identity(records), "count": len(records)}
    identity = fingerprint({"scheme": scheme, "splits": {
        split: info["identity"] for split, info in split_manifests.items()}})
    write_json(root / "manifest.json", {"scheme": scheme, "splits": split_manifests,
                                        "split_membership": membership,
                                        "identity": identity})
    return identity


def preprocess_splits(root, splits, config, workers, force=False, verify=False, *, deadline=math.inf):
    validate_splits(splits)
    scheme = {"version": CACHE_VERSION, "config": preprocessing_config(config),
              "libraries": {name: version(name) for name in ("mne", "numpy", "scipy", "pandas")}}
    record_ids = [record_id for split in SPLITS for record_id in splits[split]]
    worker_count = min(workers, len(record_ids))
    finished = {}
    failures = {}
    reused_count = 0
    worker_peak = 0
    start = time.monotonic()
    cpu_start = resource.getrusage(resource.RUSAGE_CHILDREN)

    def failed(record_id, error):
        failures[record_id] = f"{type(error).__name__}: {error}"
        print(f"Failed {record_id}: {failures[record_id]}", file=sys.stderr, flush=True)

    def record_progress():
        completed = len(finished) + len(failures)
        if completed % 10 == 0 or completed == len(record_ids):
            elapsed = time.monotonic() - start
            print(f"Preprocess {completed}/{len(record_ids)} in {elapsed:.1f} s "
                  f"({completed * 60 / elapsed:.1f} recordings/min, "
                  f"{reused_count} reused, {len(failures)} failed)", flush=True)

    print(f"Preprocessing {len(record_ids)} recordings with {worker_count} workers", flush=True)
    with exclusive_writer(root / ".preprocess.lock"):
        remaining = iter(record_ids)
        with ProcessPoolExecutor(max_workers=worker_count,
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            pending = {}

            def submit_pending():
                while len(pending) < 2 * worker_count and time.monotonic() < deadline:
                    record_id = next(remaining, None)
                    if record_id is None:
                        return
                    try:
                        source = source_identity(record_id)
                        job = executor.submit(cache_recording, root, scheme, record_id, source,
                                              force, verify)
                    except Exception as exc:
                        failed(record_id, exc)
                        record_progress()
                    else:
                        pending[job] = record_id

            submit_pending()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    record_id = pending.pop(job)
                    try:
                        entry, reused, rss = job.result()
                        finished[record_id] = entry
                        reused_count += int(reused)
                        worker_peak = max(worker_peak, rss)
                    except Exception as exc:
                        failed(record_id, exc)
                    record_progress()
                submit_pending()
        entries = {split: [finished[record_id] for record_id in splits[split] if record_id in finished]
                   for split in SPLITS}
        elapsed = time.monotonic() - start
        cpu_end = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_seconds = cpu_end.ru_utime + cpu_end.ru_stime - cpu_start.ru_utime - cpu_start.ru_stime
        print(f"Cache writes: {len(finished) - reused_count} in {elapsed:.2f} s. "
              f"Parent peak RSS {peak_rss_mib():.0f} MiB, largest worker peak {worker_peak:.0f} MiB, "
              f"worker CPU {100 * cpu_seconds / elapsed:.0f}% (100% = one core).")
        write_json(root / "preprocess_report.json", {"scheme": scheme, "entries": entries,
                                                     "failures": failures})
        if failures:
            raise RuntimeError(f"{len(failures)} recordings failed. See {root / 'preprocess_report.json'}. "
                               "No new complete manifest was published.")
        if len(finished) != len(record_ids):
            print("Preprocessing stopped for the time budget. Rerun to reuse completed recordings.",
                  flush=True)
            return None
        identity = publish_manifests(root, scheme, entries, splits)
        print(f"Published cache {identity} at {root}", flush=True)
        return identity


def load_cached_splits(root, config, splits, verify=False):
    start = time.monotonic()
    try:
        manifest = read_json(root / "manifest.json")
    except FileNotFoundError as exc:
        raise ValueError(f"No complete cache at {root}. Run --mode preprocess first.") from exc
    scheme = manifest["scheme"]
    if (scheme["version"] != CACHE_VERSION or scheme["config"] != preprocessing_config(config)):
        raise ValueError("Cache version or preprocessing configuration does not match this run")
    scheme_id = fingerprint(scheme)
    splits_meta = manifest["splits"]
    if set(splits_meta) != set(SPLITS):
        raise ValueError("This cache uses a different split layout. Rerun --mode preprocess with train and val globs.")
    if fingerprint({"scheme": scheme, "splits": {s: splits_meta[s]["identity"] for s in SPLITS}
                    }) != manifest["identity"]:
        raise ValueError("Cache manifest identity is invalid")
    data = {}
    for split in splits:
        split_meta = splits_meta[split]
        payload = read_json(root / split_meta["path"])
        entries = payload["entries"]
        if (payload["split"] != split or fingerprint(payload) != split_meta["manifest_digest"]
                or split_identity(entries) != split_meta["identity"]
                or len(entries) != split_meta["count"] or not entries):
            raise ValueError(f"Invalid {split} cache manifest")
        data[split] = {}
        for entry in entries:
            try:
                metadata, directory = record_metadata(root, entry, verify)
                if metadata["scheme_id"] != scheme_id:
                    raise ValueError("record has a different preprocessing fingerprint")
                data[split][entry["record_id"]] = {
                    "directory": directory,
                    "patient": metadata["patient"],
                    "indices": {category: [range(*r) for r in metadata["indices"][category]]
                                for category in SEGMENTS},
                }
            except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError) as exc:
                raise ValueError(f"Invalid cached recording {entry['record_id']}: {exc}. "
                                 "Rerun preprocessing to repair the cache.") from exc
    print(f"Opened cache manifests and validated array headers for "
          f"{sum(map(len, data.values()))} recordings in {time.monotonic() - start:.2f} s.")
    identity = {"manifest": manifest["identity"],
                "splits": {s: splits_meta[s]["identity"] for s in SPLITS}}
    return data, identity
