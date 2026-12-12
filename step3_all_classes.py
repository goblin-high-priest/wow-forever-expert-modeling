'''
Downloads the other 8 classes in one go (for each class, the most popular DPS spec in raids),
6 bosses x 80 fights per class.
Each class runs step3_download.py on its own. Fights that are already downloaded are skipped,
so this can be stopped and restarted at any time.

Run: caffeinate -i python3 step3_all_classes.py              # 2 classes at the same time (default)
     caffeinate -i python3 step3_all_classes.py --parallel 1
'''
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

CLASSES = [  # (class, spec) -- the spec with the largest share in the 12/11 rankings
    ("Warrior", "Fury"),
    ("Warlock", "Affliction"),
    ("Rogue", "Subtlety"),
    ("Hunter", "Marksmanship"),
    ("Priest", "Shadow"),
    ("Shaman", "Enhancement"),
    ("Druid", "Balance"),
    ("Paladin", "Retribution"),
]
HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--parallel", type=int, default=2)
args = parser.parse_args()


def download_class(class_spec):
    '''
    Runs step3_download.py for one (class, spec) and writes its output to a log file
    Output: a one-line summary
    '''
    cls, spec = class_spec
    log_path = os.path.join(HERE, f"step3_log_{cls}_{spec}.txt".lower())
    start_time = time.time()

    with open(log_path, "a", encoding="utf-8") as f:
        process = subprocess.run(
            [sys.executable, "-u", os.path.join(HERE, "step3_download.py"),
             "--cls", cls, "--spec", spec, "--bosses", "small"],
            stdout=f, stderr=subprocess.STDOUT, cwd=HERE
        )

    minutes = (time.time() - start_time) / 60
    message = (
        f"[{time.strftime('%H:%M:%S')}] {cls} {spec} done "
        f"(exit code = {process.returncode}, {minutes:.0f} minutes), log: {os.path.basename(log_path)}"
    )
    print(message, flush=True)
    return message


print(f"Downloading {len(CLASSES)} classes, {args.parallel} at a time ...", flush=True)
with ThreadPoolExecutor(args.parallel) as executor:
    results = list(executor.map(download_class, CLASSES))

print("\nAll done:")
for result in results:
    print(" ", result)
