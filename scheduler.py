import argparse, subprocess, sys, time
from datetime import datetime

INTERVAL = 6 * 60 * 60

def run_once():
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Starting run_analytics.py...")
    r = subprocess.run([sys.executable, "run_analytics.py"], check=False)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Exit code: {r.returncode}")
    return r.returncode

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    if a.once:
        sys.exit(run_once())
    while True:
        run_once()
        time.sleep(INTERVAL)

if __name__ == "__main__":
    main()
