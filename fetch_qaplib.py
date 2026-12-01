"""Download the eight QAPLIB instances used in the paper into data/qaplib/ (from the copy
distributed with the R package qap, https://github.com/mhahsler/qap)."""
import os
import urllib.request

NAMES = ["nug12", "chr12a", "had12", "rou12", "scr12", "tai12a", "els19", "nug20"]
URL = "https://raw.githubusercontent.com/mhahsler/qap/master/inst/qaplib/{}.dat"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qaplib")
os.makedirs(out, exist_ok=True)
for n in NAMES:
    urllib.request.urlretrieve(URL.format(n), os.path.join(out, n + ".dat"))
    print("saved", n)
