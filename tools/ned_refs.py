"""Get NED reference counts (papers that mention the object) by name.

Usage: python tools/ned_refs.py "ESO 575- G 029" "CGCG 016-073" ...
Parses the Refs column from NED's legacy pre_text object search.
"""
import re
import sys
import time

import requests

URL = "https://ned.ipac.caltech.edu/cgi-bin/nph-objsearch"


def refs(name):
    t = requests.get(URL, params={"objname": name, "extend": "no", "of": "pre_text"},
                     timeout=60).text
    for ln in (re.sub(r"<[^>]*>", "", l) for l in t.splitlines()):
        if "Retrieve" in ln:
            # the seven integers before "Retrieve": Refs Notes Phot Posn Vel/z Diam Assoc
            ints = re.findall(r"\s(\d+)(?=\s)", ln.split("Retrieve")[0] + " ")
            return int(ints[-7]) if len(ints) >= 7 else None
    return None


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(f"{refs(n)!s:>5}  {n}")
        time.sleep(1)
