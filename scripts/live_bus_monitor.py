#!/usr/bin/env python3
"""
NatokeioBus v2.1 Live Telemetry Monitor — 10 Hz real-time SSH stream from Akai MPC X.
Displays all 8 Bus Slots (Role, Auto-Sidechain link, Envelope, GR dB, Sub/Mid/High 3-band clash meters,
Master Console remote Trim/Punch, Master Headroom Guard, and MPC X SoC temp).
"""
import struct
import subprocess
import sys
import time

MPC_HOST = "root@192.168.1.104"
SHM_PATH = "/tmp/natokeio_mpc_bus_v2.shm"
GENRES = [
    "Boom Bap MPC",
    "Trap / 808",
    "House/Techno",
    "DnB / Breaks",
    "Pop/R&B Voc",
    "Lo-Fi Chill",
    "Rock / Punk",
    "Club Master",
]
ROLES = [
    "AUTO",
    "KICK",
    "808/BASS",
    "DRUMS",
    "PIANO",
    "STRINGS",
    "VOCAL",
    "LEAD",
    "FX/PERC",
]

RST = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
DIM = "\033[2m"


def bar(val, width=12, color=GREEN):
    v = max(0.0, min(1.0, val))
    n = int(round(v * width))
    return f"{color}{'█' * n}{DIM}{'░' * (width - n)}{RST}"


def render(raw: bytes, temp_c: str):
    out = ["\033[H\033[2J"]
    out.append(f"{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════════════════╗{RST}")
    out.append(f"{BOLD}{CYAN}║  NATOKEIO MPC SUITE v2.1 — LIVE BUS & CLASH GUARD MONITOR (192.168.1.104)    ║{RST}")
    out.append(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════════════════╝{RST}")

    if len(raw) < 308:
        out.append(f"\n  {YELLOW}Odotetaan NatokeioBus-dataa ({SHM_PATH})...{RST}")
        out.append("  Lisää MPC X:ssä Insert FX -> Natokeio Audio -> Track Strip / Master Console.")
        sys.stdout.write("\n".join(out) + "\n")
        sys.stdout.flush()
        return

    magic, genre, amix, amast, _pad, vprio, gsc, htrim = struct.unpack_from("<IBBBBfff", raw, 0)
    gname = GENRES[genre % len(GENRES)]
    ht_col = RED if htrim < -1.5 else (YELLOW if htrim < -0.2 else GREEN)
    out.append(
        f"  {BOLD}Genre:{RST} {MAGENTA}{gname:<12}{RST}  "
        f"{BOLD}Auto-Mix:{RST} {GREEN if amix else DIM}{'ON ' if amix else 'OFF'}{RST}  "
        f"{BOLD}Auto-Master:{RST} {GREEN if amast else DIM}{'ON ' if amast else 'OFF'}{RST}  "
        f"{BOLD}VocPrio:{RST} {int(vprio*100):3d}%  "
        f"{BOLD}SC:{RST} {int(gsc*100):3d}%  "
        f"{BOLD}SoC:{RST} {CYAN}{temp_c}{RST}"
    )
    out.append(
        f"  {BOLD}Master Headroom Guard:{RST} {ht_col}{htrim:+5.2f} dB{RST}   "
        f"{DIM}(Magic: 0x{magic:08X} | Ctrl+C lopettaa){RST}\n"
    )
    out.append(
        f"  {BOLD}SL  ROLE      SC-LINK     ENVELOPE     GR (dB)       SUB     MID     HIGH    TRIM   PUNCH{RST}"
    )
    out.append("  " + "─" * 90)

    active_n = 0
    for i in range(8):
        act, role, sc, _p, env, gr, trim, punch, b_sub, b_mid, b_hi, hb = struct.unpack_from(
            "<BBBBfffffffI", raw, 20 + i * 36
        )
        rname = ROLES[role % len(ROLES)]
        if act:
            active_n += 1
            if sc > 0:
                sc_str = f"{YELLOW}SC <- #{sc:<3}{RST}"
            elif role in (1, 3, 6):
                sc_str = f"{CYAN}TRIGGER   {RST}"
            else:
                sc_str = f"{DIM}FREE      {RST}"
            gr_norm = min(1.0, abs(gr) / 12.0)
            gr_col = RED if gr < -6.0 else (YELLOW if gr < -1.5 else GREEN)
            out.append(
                f"  {BOLD}#{i+1}{RST}  {GREEN}{rname:<9}{RST} {sc_str} "
                f"{bar(env, 10, GREEN)}  {gr_col}{gr:+5.1f}{RST} {bar(gr_norm, 6, gr_col)} "
                f"{bar(b_sub*2.5, 6, MAGENTA)}  {bar(b_mid*2.5, 6, CYAN)}  {bar(b_hi*2.5, 6, YELLOW)}  "
                f"{trim:+5.1f}  {int(punch*100):3d}%"
            )
        else:
            out.append(f"  {DIM}#{i+1}  ---       (vapaa slotti){RST}")

    out.append("  " + "─" * 90)
    out.append(f"  {BOLD}Aktiivisia raitoja:{RST} {active_n}/8   {DIM}Päivitetty: {time.strftime('%H:%M:%S')}{RST}")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def main():
    remote_loop = (
        'while true; do '
        'T=$(awk "{printf \\"%.1fC\\", \\$1/1000}" /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo "N/A"); '
        'printf "TEMP:%s\\n" "$T"; '
        f'if [ -f "{SHM_PATH}" ]; then '
        f'  dd if="{SHM_PATH}" bs=320 count=1 2>/dev/null | od -tx1 -v | awk "{{for(i=2;i<=NF;i++) printf \\"%s\\", \\$i}} END{{print \\"\\"}}"; '
        'else echo "NOSHM"; fi; '
        'sleep 0.15; '
        'done'
    )
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", MPC_HOST, remote_loop],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    temp_c = "N/A"
    try:
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("TEMP:"):
                temp_c = line[5:]
            elif line == "NOSHM":
                render(b"", temp_c)
            elif len(line) >= 616:
                try:
                    raw = bytes.fromhex(line[:640])
                    render(raw, temp_c)
                except ValueError:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
