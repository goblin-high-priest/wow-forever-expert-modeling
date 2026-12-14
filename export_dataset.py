'''
Exports the processed dataset for public release.
Player names and report codes are replaced with anonymous IDs.
'''
import os

from common import HERE, anonymize, load


df = load()
df["player"] = df["player"].map(lambda name: anonymize(name, "player_"))
df["fight_key"] = df["fight_key"].map(lambda key: anonymize(key, "fight_"))
df["raid_id"] = df["raid_id"].map(lambda key: anonymize(key, "raid_"))

# Turn the sequence columns into space-separated strings so they fit in a CSV
df["seq_labels"] = df["seq_labels"].map(lambda labels: " ".join(map(str, labels)))
df["seq_dt"] = df["seq_dt"].map(lambda gaps: " ".join(f"{x:.2f}" for x in gaps))

out_path = os.path.join(HERE, "release", "samples_anonymized.csv.gz")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False, compression="gzip")

print(f"Saved to {out_path}")
print(f"File size = {os.path.getsize(out_path) / 1e6:.1f} MB, shape = {df.shape}")
