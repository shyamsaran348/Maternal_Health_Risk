import os

log_path = os.path.join(os.path.dirname(__file__), "training_log.txt")
with open(log_path, "r", errors="replace") as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")
print(f"File size: {os.path.getsize(log_path)} bytes")
print()

# Print key progress lines
keywords = ["EXPERIMENT", "Best model", "Done in", "Train samples", "SMOTE training", "CTGAN training", "class distribution"]
for line in lines:
    s = line.strip()
    for kw in keywords:
        if kw in s:
            print(s[:140])
            break

print("\n--- Last 30 non-empty lines ---")
non_empty = [l.rstrip() for l in lines if l.strip()]
for l in non_empty[-30:]:
    print(l[:140])

