"""Download the official GTSRB archives and prepare train/val/test manifests."""

import argparse
import csv
from contextlib import contextmanager
from http.client import HTTPException
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile

ARCHIVE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": 276294756,
    "GTSRB_Final_Test_Images.zip": 88978620,
    "GTSRB_Final_Test_GT.zip": 99620,
}
NUM_CLASSES = 43
VAL_FRACTION = 0.2
SPLIT_SEED = 42
MANIFESTS = ("train.csv", "val.csv", "test.csv")
TRAIN_IMAGE = re.compile(r"(\d{5})_(\d{5})\.ppm")
TEST_IMAGE = re.compile(r"\d{5}\.ppm")


@contextmanager
def download_lock(directory):
    """Use one downloader per archive directory, including during retries."""
    lock_path = directory / ".download.lock"
    with lock_path.open("ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another download is using {}.".format(directory)) from error
        # Closing the file handle releases the lock even if the download is interrupted.
        yield


def download_archive(url, partial, total):
    received = partial.stat().st_size if partial.exists() else 0
    if received == total:
        return
    if received > total:
        raise ValueError("Rename the oversized partial file and retry: {}".format(partial))

    headers = {"Range": "bytes={}-".format(received)} if received else {}
    print(
        "Connecting for {} ({:.1%} already on disk)...".format(partial.stem, received / total),
        flush=True,
    )
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        # A server may ignore Range and send the complete ZIP again.
        if response.status == 200:
            received = 0
            mode = "wb"
        elif response.status == 206 and response.headers.get("Content-Range") == (
            "bytes {}-{}/{}".format(received, total - 1, total)
        ):
            mode = "ab"
        else:
            raise URLError("Unexpected response for requested archive range.")

        last_progress = start_time = time.monotonic()
        start_byte = received
        with partial.open(mode) as target:
            while True:
                chunk = response.read1(256 * 1024)
                if not chunk:
                    break
                if received + len(chunk) > total:
                    raise URLError("Response exceeds the published archive size.")
                target.write(chunk)
                received += len(chunk)
                now = time.monotonic()
                if now - last_progress >= 5 or received == total:
                    target.flush()
                    speed = (received - start_byte) / max(now - start_time, 0.001)
                    print(
                        "{:5.1%}  {:.1f}/{:.1f} MiB  {:.0f} KiB/s".format(
                            received / total, received / 2**20, total / 2**20, speed / 1024,
                        ),
                        flush=True,
                    )
                    last_progress = now
    if received != total:
        raise URLError("Connection closed after {} of {} bytes.".format(received, total))


def get_archive(directory, name, offline):
    path = directory / name
    if path.is_file():
        if not is_zipfile(path):
            raise ValueError("Invalid ZIP. Replace it with a complete archive: {}".format(path))
        return path
    if offline:
        raise FileNotFoundError("Missing archive: {}".format(path))

    partial = path.with_name(name + ".part")
    for attempt in range(1, 4):
        try:
            download_archive(ARCHIVE_URL + name, partial, ARCHIVES[name])
            break
        except (KeyboardInterrupt, URLError, HTTPException, TimeoutError, ConnectionError) as error:
            if isinstance(error, KeyboardInterrupt):
                print("Download interrupted. Run this command again to resume.", flush=True)
                raise
            print("Download attempt {}/3 failed: {}".format(attempt, error), flush=True)
            if attempt == 3:
                raise RuntimeError(
                    "Run again to resume, or upload the official ZIPs and use --offline."
                ) from error
            time.sleep(2)

    if not is_zipfile(partial):
        raise ValueError("Invalid downloaded ZIP. Rename the partial file and retry: {}".format(partial))
    partial.replace(path)
    print("Downloaded {}".format(name), flush=True)
    return path


def extract_images(archive, root, training):
    rows = []
    subdir = root / "images" / ("train" if training else "test")
    subdir.mkdir(parents=True)
    seen = set()
    with ZipFile(archive) as source:
        for item in source.infolist():
            name = PurePosixPath(item.filename)
            if training:
                match = TRAIN_IMAGE.fullmatch(name.name)
                if not match or not re.fullmatch(r"\d{5}", name.parent.name):
                    continue
                label = int(name.parent.name)
                if label >= NUM_CLASSES:
                    raise ValueError("Unexpected training label: {}".format(label))
                destination = subdir / name.parent.name / name.name
                track = int(match.group(1))
                rows.append((destination.relative_to(root).as_posix(), label, track))
            else:
                if not TEST_IMAGE.fullmatch(name.name):
                    continue
                destination = subdir / name.name
            if destination in seen:
                raise ValueError("Duplicate image: {}".format(destination))
            seen.add(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as image, destination.open("wb") as output:
                shutil.copyfileobj(image, output)
    return rows, seen


def split_training(rows):
    rng = random.Random(SPLIT_SEED)
    validation_tracks = {}
    for label in range(NUM_CLASSES):
        tracks = sorted({track for _, cls, track in rows if cls == label})
        count = min(len(tracks) - 1, max(1, round(len(tracks) * VAL_FRACTION)))
        if count < 1:
            raise ValueError("Class {} has fewer than two tracks".format(label))
        validation_tracks[label] = set(rng.sample(tracks, count))
    train, val = [], []
    for path, label, track in sorted(rows):
        target = val if track in validation_tracks[label] else train
        target.append((path, label))
    return train, val


def read_test_labels(archive, root, extracted):
    with ZipFile(archive) as source:
        [annotation] = [
            entry for entry in source.namelist()
            if PurePosixPath(entry).name.casefold() == "gt-final_test.csv"
        ]
        lines = source.read(annotation).decode("utf-8-sig").splitlines()
    rows = []
    used = set()
    for row in csv.DictReader(lines, delimiter=";"):
        filename = row["Filename"]
        label = int(row["ClassId"])
        path = root / "images" / "test" / filename
        if path not in extracted or path in used or not 0 <= label < NUM_CLASSES:
            raise ValueError("Invalid or duplicate test annotation: {}".format(row))
        used.add(path)
        rows.append((path.relative_to(root).as_posix(), label))
    if used != extracted:
        raise ValueError("Test images and ground truth do not match")
    return sorted(rows)


def prepare(data_dir, archive_dir, offline):
    if data_dir.exists():
        if all((data_dir / filename).is_file() for filename in MANIFESTS):
            print("Dataset is already prepared at {}".format(data_dir))
            return
        raise FileExistsError("Choose a new --data-dir. Incomplete directory: {}".format(data_dir))

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    with download_lock(archive_dir):
        training_zip, test_zip, labels_zip = [
            get_archive(archive_dir, filename, offline) for filename in ARCHIVES
        ]

    print("Extracting images and writing manifests", flush=True)
    with TemporaryDirectory(prefix="gtsrb-", dir=data_dir.parent) as staging:
        root = Path(staging) / "dataset"
        root.mkdir()
        training, _ = extract_images(training_zip, root, training=True)
        _, test_images = extract_images(test_zip, root, training=False)
        if len(training) != 39209 or len(test_images) != 12630:
            raise ValueError("Expected official GTSRB counts (39209 train, 12630 test).")
        train, val = split_training(training)
        test = read_test_labels(labels_zip, root, test_images)
        for name, rows in zip(MANIFESTS, (train, val, test)):
            with (root / name).open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("path", "label"))
                writer.writerows(rows)
            print("{}: {}".format(name, len(rows)), flush=True)
        root.rename(data_dir)

    print("Dataset is ready at {}".format(data_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/gtsrb"))
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--offline", action="store_true", help="Use only existing ZIP files")
    args = parser.parse_args()
    prepare(args.data_dir.resolve(), args.archives.resolve(), args.offline)


if __name__ == "__main__":
    main()

