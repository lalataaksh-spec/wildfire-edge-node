"""
analyse_device_log.py: local analysis of data captured from the Wildfire Edge Node.

Parses the ESP32-S3 serial log (copied from the Wokwi serial monitor or a real board),
then produces:
  * device_log.csv           tidy per-second table (time, sensors, P(fire), state, latency)
  * device_events.csv        state changes, alarms and cloud uploads
  * fig_device_timeline.png  sensors, P(fire) vs threshold and node state over the test run
  * fig_device_latency.png   distribution of on-device inference latency
  * device_summary.json      latency statistics, confirmation delay, time in each state, upload results

Usage:  python analyse_device_log.py wokwi_serial_log.txt [--threshold 0.40] [--out outputs/]
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["ms", "temp", "hum", "tvoc", "eco2", "h2", "ethanol", "pm25", "prob", "state", "latency_us"]
STATE_NAMES = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}
ROW = re.compile(r"^\d+,(-?[\d.]+,){9}\d+$")


def parse(text):
    rows, events, last_ms = [], [], 0
    for line in text.splitlines():
        line = line.strip()
        if ROW.match(line):
            v = line.split(","); rows.append([float(x) for x in v]); last_ms = int(v[0])
        elif line.startswith("[STATE]"):
            m = re.search(r"(\w+) -> (\w+) \(p=([\d.]+)(?:, (.*))?\)", line)
            if m: events.append({"ms": last_ms, "type": "state", "from": m[1], "to": m[2], "p": float(m[3]), "cause": m[4] or ""})
        elif line.startswith("[CLOUD]"):
            m = re.search(r"HTTP (-?\d+) entry=(\S*) \((\d+) ms\)", line)
            if m: events.append({"ms": last_ms, "type": "cloud", "http": int(m[1]), "entry": m[2], "upload_ms": int(m[3])})
        elif line.startswith("[ALERT]"):
            events.append({"ms": last_ms, "type": "silence"})
    df = pd.DataFrame(rows, columns=COLS)
    df["t_s"] = (df["ms"] - df["ms"].iloc[0]) / 1000.0
    df["state"] = df["state"].astype(int)
    return df, pd.DataFrame(events)


def confirmation_delays(df, thr):
    """Seconds from the first above-threshold sample to ALARM, for each alarm episode (AI-triggered)."""
    out, start = [], None
    for _, r in df.iterrows():
        if r.prob >= thr and start is None and r.state != 2: start = r.t_s
        if r.prob < thr and r.state != 2: start = None
        if r.state == 2 and start is not None: out.append(round(r.t_s - start, 2)); start = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("--threshold", type=float, default=0.40); ap.add_argument("--out", default="outputs")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, ev = parse(Path(a.log).read_text(encoding="utf-8", errors="ignore"))
    df.to_csv(out / "device_log.csv", index=False); ev.to_csv(out / "device_events.csv", index=False)

    # ---- timeline figure -------------------------------------------------------------------------
    fig, ax = plt.subplots(4, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1.2, 0.6]})
    ax[0].semilogy(df.t_s, df.tvoc.clip(lower=1), label="TVOC (ppb)", color="#2E86AB")
    ax[0].semilogy(df.t_s, df.pm25.clip(lower=0.1), label="PM2.5", color="#8E5EA2")
    ax[0].set_ylabel("gas / PM (log)"); ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    ax[1].plot(df.t_s, df.hum, color="#4C9F70", label="Humidity (%)")
    ax[1].plot(df.t_s, df.temp, color="#D1495B", label="Temperature (°C)")
    ax[1].legend(loc="upper left", fontsize=8, frameon=False)
    ax[2].plot(df.t_s, df.prob, color="#333", label="P(fire) on device")
    ax[2].axhline(a.threshold, ls="--", color="#D1495B", lw=1, label=f"threshold {a.threshold:.2f}")
    ax[2].axhline(a.threshold / 2, ls=":", color="#E8A33D", lw=1, label="warning band")
    ax[2].set_ylim(0, 1); ax[2].set_ylabel("P(fire)"); ax[2].legend(loc="upper left", fontsize=8, frameon=False)
    colors = {0: "#4C9F70", 1: "#E8A33D", 2: "#D1495B"}
    dt = np.diff(df.t_s.to_numpy(), append=df.t_s.iloc[-1] + 1.0)
    for t0, w, s in zip(df.t_s, dt, df.state):
        ax[3].broken_barh([(t0, w)], (0, 1), color=colors[s], linewidth=0)
    from matplotlib.patches import Patch
    ax[3].legend(handles=[Patch(color=c, label=STATE_NAMES[k]) for k, c in colors.items()],
                 loc="upper left", ncol=3, fontsize=8, frameon=True, framealpha=0.9)
    ax[3].set_ylim(0, 1.35); ax[3].set_yticks([]); ax[3].set_ylabel("state")
    if not ev.empty and "type" in ev:
        for _, e in ev[ev.type == "cloud"].iterrows():
            t = (e.ms - df.ms.iloc[0]) / 1000.0
            ax[3].axvline(t, color="#1F4E79" if e.http == 200 else "#999", lw=0.8)
    ax[3].set_xlabel("time since calibration finished (s)   |   vertical ticks = cloud uploads (blue = HTTP 200)")
    for x in ax: x.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Wildfire Edge Node: on-device data captured during the Wokwi test run", fontsize=11)
    plt.tight_layout(); plt.savefig(out / "fig_device_timeline.png", dpi=180); plt.close()

    # ---- latency figure ---------------------------------------------------------------------------
    plt.figure(figsize=(6, 3))
    plt.hist(df.latency_us, bins=30, color="#2E86AB")
    plt.xlabel("inference latency (µs)"); plt.ylabel("samples"); plt.title("On-device inference latency (ESP32-S3, Wokwi)")
    plt.tight_layout(); plt.savefig(out / "fig_device_latency.png", dpi=180); plt.close()

    # ---- summary ----------------------------------------------------------------------------------
    cloud = ev[ev.type == "cloud"] if not ev.empty and "type" in ev else pd.DataFrame()
    summ = {
        "samples": int(len(df)), "duration_s": round(float(df.t_s.iloc[-1]), 1),
        "latency_us": {"mean": round(float(df.latency_us.mean()), 1), "median": float(df.latency_us.median()),
                       "p95": float(df.latency_us.quantile(.95)), "max": float(df.latency_us.max())},
        "time_in_state_s": {STATE_NAMES[k]: int(v) for k, v in df.state.value_counts().sort_index().items()},
        "alarm_confirmation_delay_s": confirmation_delays(df, a.threshold),
        "state_changes": [] if ev.empty else ev[ev.type == "state"][["from", "to", "p", "cause"]].to_dict("records"),
        "cloud_uploads": {"attempts": int(len(cloud)),
                          "http_200": int((cloud.http == 200).sum()) if len(cloud) else 0,
                          "mean_upload_ms": round(float(cloud.upload_ms.mean()), 0) if len(cloud) else None},
    }
    json.dump(summ, open(out / "device_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
