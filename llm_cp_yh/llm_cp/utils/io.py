import os, csv

def write_csv(path, row):
    header = ["CP", "SEQ", "BATCH", "KV_MB", "KV_TIME_MS", "COMM_MB", "COMM_TIME_MS", "E2E_MS"]
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        w.writerow(row)