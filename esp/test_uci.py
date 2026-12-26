"""Talk UCI to Xiaozu-S3 over USB Serial/JTAG.

Usage: python test_uci.py [COM4] [--fen ...] [--moves ...]
Sends: uci -> position startpos (or fen) -> go, prints replies and timing.
"""
import sys
import time

import serial

port = "COM4"
args = sys.argv[1:]
want_prof = "--prof" in args
args = [a for a in args if a != "--prof"]
for a in args:
    if not a.startswith("--"):
        port = a

ser = serial.Serial(port, 115200, timeout=0.2)
ser.reset_input_buffer()


def read_until(keyword, timeout=120.0):
    buf = b""
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = ser.read(256)
        if b:
            buf += b
            if keyword.encode() in buf:
                break
    return buf.decode("utf-8", "replace")


def send(s):
    ser.write((s + "\n").encode())
    ser.flush()


# wake / drain boot messages
time.sleep(0.3)
ser.reset_input_buffer()

send("uci")
out = read_until("uciok", 10)
print("=== uci ===\n" + out)

send("isready")
print("=== isready ===\n" + read_until("readyok", 10))

send("position startpos")
if want_prof:
    send("prof")
    print("=== prof ===\n" + read_until("prof 1", 5))
send("go")
t0 = time.time()
out = read_until("bestmove", 180)
dt = time.time() - t0
print("=== go ===\n" + out)
print("wall %.2fs" % dt)
ser.close()
