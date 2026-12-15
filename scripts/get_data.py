"""Download the public "Medical Appointment No Shows" dataset and verify it.

Same file as in Assignment 1 (MD5 cc55525d...). Two public GitHub mirrors are
tried in turn; the file is accepted only if its checksum matches.

usage: python -m scripts.get_data
"""

import hashlib
import urllib.request
from pathlib import Path

from training.data_prep import EXPECTED_MD5, RAW

MIRRORS = [
    "https://raw.githubusercontent.com/mroker242/no-show-appointments/master/"
    "noshowappointments-kagglev2-may-2016.csv",
    "https://raw.githubusercontent.com/MostafaWahdan/NoShowAppointments/master/"
    "noshowappointments-kagglev2-may-2016.csv",
]


def main():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    for url in MIRRORS:
        try:
            data = urllib.request.urlopen(url, timeout=60).read()  # nosec - fixed https URL
        except OSError as exc:
            print(f"failed: {url} ({type(exc).__name__})")
            continue
        digest = hashlib.md5(data).hexdigest()  # nosec - checksum, not security
        if digest == EXPECTED_MD5:
            RAW.write_bytes(data)
            print(f"ok: {RAW} ({len(data)} bytes, md5 {digest})")
            return
        print(f"checksum mismatch from {url}: {digest}")
    raise SystemExit("could not get a verified copy; download it from Kaggle manually")


if __name__ == "__main__":
    main()
