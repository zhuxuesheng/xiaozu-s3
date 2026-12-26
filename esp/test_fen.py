"""Send one FEN to the board and print bestmove.

Usage: python test_fen.py "rnbakabnr/... w - - 0 1"
"""
import sys
import time

import serial

port = "COM4"
fen = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""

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


time.sleep(0.3)
ser.reset_input_buffer()
ser.write(("position fen " + fen + "\n").encode())
ser.write(b"go\n")
ser.flush()
t0 = time.time()
out = read_until("bestmove", 120)
print(out.strip())
print("wall %.2fs" % (time.time() - t0))
ser.close()
