"""Flash Xiaozu-S3 firmware (bootloader + partition table + app + Xiaozu-L weights).

Usage (IDF python has pyserial + esptool):
  python flash_xiaozu.py [--port COM4] [--baud 921600]

The board must be on its native USB port (VID 303A).
"""
import argparse
import os
import subprocess
import sys

import serial.tools.list_ports

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # xiaozu-s3/
IDF_PYTHON = r"C:\Users\boe\.espressif\python_env\idf5.5_py3.11_env\Scripts\python.exe"
ESPTOOL = r"C:\Users\boe\esp\v5.5.1\esp-idf\components\esptool_py\esptool\esptool.py"

IMAGES = [
    (0x0, os.path.join(HERE, "build", "bootloader", "bootloader.bin")),
    (0x8000, os.path.join(HERE, "build", "partition_table", "partition-table.bin")),
    (0x10000, os.path.join(HERE, "build", "xiaozu_s3.bin")),
    (0x210000, os.path.join(ROOT, "weights", "xiaozu-l.bin")),
]


def find_port():
    for p in serial.tools.list_ports.comports():
        if "303A" in (p.hwid or "").upper():
            return p.device
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", default="921600")
    args = ap.parse_args()
    port = args.port or find_port()
    if not port:
        print("No ESP32 USB port found (VID 303A). Plug the board in and retry.")
        sys.exit(1)
    cmd = [
        IDF_PYTHON, ESPTOOL, "--chip", "esp32s3", "--port", port, "--baud", args.baud,
        "--before", "default_reset", "--after", "hard_reset",
        "write_flash", "--flash_mode", "dio", "--flash_size", "detect", "--flash_freq", "80m",
    ]
    for off, path in IMAGES:
        if not os.path.isfile(path):
            print("Missing image:", path)
            sys.exit(1)
        cmd += [hex(off), path]
    print("RUN:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
