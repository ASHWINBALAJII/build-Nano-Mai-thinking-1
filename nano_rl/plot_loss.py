# plot train and val loss from log.txt , run: python scripts/plot_loss.py [log_dir]
import os
import sys
import matplotlib
matplotlib.use("Agg") # no screen on the cloud box , just save a png
import matplotlib.pyplot as plt

log_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LOG_DIR", "log")
with open(os.path.join(log_dir, "log.txt"), "r") as f:
    lines = f.readlines()

# lines look like "250 train 3.421" or "300 val 3.512"
streams = {}
for line in lines:
    step, stream, val = line.strip().split()
    if stream not in streams:
        streams[stream] = {}
    streams[stream][int(step)] = float(val) # if a resumed run logs a step again the newer one wins

# so it's easier for plotting
streams_xy = {}
for k, v in streams.items():
    xy = sorted(list(v.items()))
    streams_xy[k] = list(zip(*xy))

plt.figure(figsize=(10, 6))
xs, ys = streams_xy["train"] # training loss
plt.plot(xs, ys, label="train loss")
print("Min Train Loss:", min(ys))
if "val" in streams_xy:
    xs, ys = streams_xy["val"] # validation loss
    plt.plot(xs, ys, label="val loss", marker="o")
    print("Min Validation Loss:", min(ys))
plt.xlabel("steps")
plt.ylabel("loss")
plt.yscale("log")
plt.legend()
plt.title("MAI nano loss")
out = os.path.join(log_dir, "loss.png")
plt.savefig(out, dpi=120, bbox_inches="tight")
print(f"saved {out}")
