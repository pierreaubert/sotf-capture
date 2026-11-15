#!/usr/bin/env python3
"""PipeWire channel-identity oracle for measurement playback (sotf#258).

Creates a throwaway 8-position PipeWire null sink in the reporter's
order [FL FR FC LFE RL RR SL SR], makes it the default sink, plays
tones through the production CpalPlayback backend (the
`play_via_cpal_playback` test in tests/pipewire_oracle.rs) at the
ALSA-order stream indices the app layer computes for a 5.1 layout,
records the sink monitor with pw-record (manually linked), and
asserts each tone lands on exactly its named position. Restores the
previous default sink and destroys the test sink at the end.

Run from an all_of_sotf checkout on a PipeWire desktop:
    just test-pipewire-channels        (from sotf/)
or directly:
    cargo test --manifest-path sotf-capture/Cargo.toml \
        --test pipewire_oracle --no-run
    sotf-capture/scripts/pipewire-channel-oracle.py [--backend cpal|pipewire]

--backend pipewire additionally proves the permuted-position sink
case (sink ports declared in a shuffled order), which the ALSA path
cannot honor: it can only produce ALSA's fixed per-width order.
"""

import glob
import json
import math
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import wave

POSITIONS = ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_oracle_binary(test_name: str) -> str:
    override = os.environ.get("SOTF_ORACLE_BINARY")
    candidates = [override] if override else [
        b
        for b in glob.glob(
            os.path.join(
                ROOT,
                "sotf-capture/target/debug/build/sotf-capture/*/out/pipewire_oracle-*",
            )
        )
        if not b.endswith(".d")
    ]
    # Newest first, but a binary only counts if it actually contains
    # the requested test: feature and non-feature builds land in
    # different hash directories, and libtest exits 0 with zero tests
    # run when the filter matches nothing (silent false pass).
    for candidate in sorted(filter(None, candidates), key=os.path.getmtime, reverse=True):
        listing = subprocess.run(
            [candidate, "--list"], capture_output=True, text=True
        ).stdout
        if test_name in listing:
            return candidate
    sys.exit(
        f"no oracle binary contains test {test_name!r}; build it first:\n"
        "  cargo test --manifest-path sotf-capture/Cargo.toml "
        "--features pipewire-io --test pipewire_oracle --no-run"
    )


def pw_dump() -> list:
    return json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True).stdout)


def default_sink_id() -> int:
    out = subprocess.run(
        ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True
    ).stdout
    return int(out.split(",", 1)[0].split()[-1])


def sink_id_by_name(name: str) -> int | None:
    for obj in pw_dump():
        if "Node" not in obj.get("type", ""):
            continue
        props = (obj.get("info") or {}).get("props") or {}
        if props.get("node.name") == name:
            return int(obj["id"])
    return None


def link_monitor() -> int:
    objs = pw_dump()
    nodes = {
        o["id"]: (o.get("info") or {}).get("props") or {}
        for o in objs
        if "Node" in o.get("type", "")
    }
    monitors, inputs = {}, {}
    for obj in objs:
        if "Port" not in obj.get("type", ""):
            continue
        props = dict((obj.get("info") or {}).get("props") or {})
        props["node.name"] = (nodes.get(props.get("node.id")) or {}).get("node.name")
        alias = props.get("port.alias") or ""
        chan = props.get("audio.channel") or ""
        if alias.startswith("SotF Test 7.1 Sink:monitor_"):
            monitors[chan] = obj["id"]
        if props.get("node.name") == "pw-record" and props.get("port.direction") == "in":
            inputs[chan] = obj["id"]
    linked = 0
    for pos in POSITIONS:
        if pos in monitors and pos in inputs:
            if (
                subprocess.run(
                    ["pw-link", str(monitors[pos]), str(inputs[pos])],
                    capture_output=True,
                ).returncode
                == 0
            ):
                linked += 1
    return linked


def measure(binary: str, workdir: str, width: int, index: int, expect: list, retry: bool = False, test_name: str = "play_via_cpal_playback") -> bool:
    wav = os.path.join(workdir, f"oracle-{width}-{index}.wav")
    rec = subprocess.Popen(
        [
            "pw-record", "--target", "0",
            "--channels", "8", "--channel-map", ",".join(POSITIONS),
            "--rate", "48000", "--format", "s16", wav,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(0.6)
    linked = link_monitor()
    env = dict(
        os.environ,
        SOTF_ORACLE_WIDTH=str(width),
        SOTF_ORACLE_INDEX=str(index),
        SOTF_ORACLE_SECS="2",
    )
    run = subprocess.run(
        [binary, "--ignored", "--nocapture", test_name],
        env=env, capture_output=True, text=True, timeout=60,
    )
    time.sleep(0.4)
    rec.send_signal(signal.SIGINT)
    rec.wait(timeout=10)
    if run.returncode != 0:
        if not retry:
            # Transient ALSA/PipeWire stream-start failures happen
            # under load; one retry separates them from routing bugs.
            print(f"width={width} idx={index} playback failed once, retrying", flush=True)
            time.sleep(1.0)
            return measure(binary, workdir, width, index, expect, retry=True, test_name=test_name)
        print(f"width={width} idx={index} PLAYBACK FAILED:\n{run.stdout[-500:]}{run.stderr[-500:]}")
        return False
    with wave.open(wav) as handle:
        nch, rate, nframes = handle.getnchannels(), handle.getframerate(), handle.getnframes()
        raw = handle.readframes(nframes)
    vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
    vals = vals[int(rate * 1.0) * nch:]
    dbs = []
    for ch in range(nch):
        col = vals[ch::nch]
        rms = math.sqrt(sum(v * v for v in col) / max(1, len(col))) / 32768.0
        dbs.append(20 * math.log10(rms) if rms > 1e-6 else -120.0)
    heard = [POSITIONS[i] for i, db in enumerate(dbs) if db > -20]
    ok = heard == expect and linked == 8
    print(
        f"width={width} idx={index} expect={expect} heard={heard} "
        f"linked={linked}/8 {'OK' if ok else 'MISMATCH'}",
        flush=True,
    )
    return ok


def create_sink(positions: list) -> int:
    position_arg = " ".join(positions)
    subprocess.run(
        [
            "pw-cli", "create-node", "adapter",
            '{ factory.name=support.null-audio-sink node.name="sotf-test-sink" '
            'node.description="SotF Test 7.1 Sink" media.class=Audio/Sink '
            f"object.linger=true audio.position=[ {position_arg} ] }}",
        ],
        check=True, capture_output=True,
    )
    time.sleep(1.0)
    sink = sink_id_by_name("sotf-test-sink")
    if sink is None:
        print("test sink did not appear")
        raise SystemExit(1)
    return sink


def destroy_sink() -> None:
    while (stale := sink_id_by_name("sotf-test-sink")) is not None:
        subprocess.run(["pw-cli", "destroy", str(stale)], check=False, capture_output=True)
        time.sleep(0.3)


def run_cases(binary: str, test_name: str) -> bool:
    # ALSA fixed order (oracle-measured): [FL FR RL RR FC LFE SL SR].
    # A 5.1 layout routed by role therefore uses indices
    # FL=0 FR=1 FC=4 LFE=5 SL=6 SR=7 at width 8.
    cases = [
        (8, 0, ["FL"]), (8, 1, ["FR"]), (8, 4, ["FC"]),
        (8, 5, ["LFE"]), (8, 6, ["SL"]), (8, 7, ["SR"]),
        (2, 0, ["FL"]), (2, 1, ["FR"]),
    ]
    with tempfile.TemporaryDirectory(prefix="sotf-oracle-") as workdir:
        results = []
        for width, index, expect in cases:
            results.append(measure(binary, workdir, width, index, expect, test_name=test_name))
            time.sleep(1.0)  # let the sink driver go fully idle
    return all(results)


def main() -> int:
    backend = "cpal"
    if "--backend" in sys.argv:
        backend = sys.argv[sys.argv.index("--backend") + 1]
    if backend not in ("cpal", "pipewire"):
        print(f"unknown backend {backend!r}")
        return 2
    test_name = "play_via_cpal_playback" if backend == "cpal" else "play_via_pipewire_playback"
    binary = find_oracle_binary(test_name)
    # A leftover test sink from a killed earlier run would make the
    # monitor linking ambiguous (two nodes, same name).
    destroy_sink()
    previous_default = default_sink_id()
    try:
        sink = create_sink(POSITIONS)
        subprocess.run(["wpctl", "set-default", str(sink)], check=True)
        print(f"== backend={backend}, standard-order sink ==")
        ok = run_cases(binary, test_name)
        if backend == "pipewire":
            # Same routing expectations, sink ports declared shuffled:
            # only explicit stream positions survive this.
            destroy_sink()
            permuted = ["SL", "SR", "FL", "FR", "LFE", "FC", "RR", "RL"]
            sink = create_sink(permuted)
            subprocess.run(["wpctl", "set-default", str(sink)], check=True)
            print("== backend=pipewire, permuted-position sink ==")
            ok = run_cases(binary, test_name) and ok
        print("ALL OK" if ok else "FAILURES PRESENT")
        return 0 if ok else 1
    finally:
        subprocess.run(["wpctl", "set-default", str(previous_default)], check=False)
        destroy_sink()


if __name__ == "__main__":
    sys.exit(main())
