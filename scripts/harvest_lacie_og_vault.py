#!/usr/bin/env python3
"""
Natokeio OG LaCie Vault Harvester — Thermal-Guarded (<80°C) Batch Clip & 16-Pad .xpm Kit Builder.
Extracts transient-aligned, normalized 44.1kHz 16-bit stereo WAV chops & one-shots from LaCie's
OG DnB (southpaw), 90s Rap, Splice 170-172 BPM DnB FLACs, RJD2 Vinyl, and THE METALL!,
packages them into Bank A (Instrument 37..52 + PadNoteMap) 16-pad .xpm kits,
and syncs them straight to Akai MPC X SSD (/media/uker/MPCX_Production_Library/Natokeio_OG_LaCie_Vault).
"""
import concurrent.futures
import glob
import os
import re
import subprocess
import time
import wave
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

OUT_ROOT = Path("/mnt/nvme/natokeio_mpc_forge/lacie_og_vault")
MPC_HOST = "root@192.168.1.104"
MPC_DEST = "/media/uker/MPCX_Production_Library/Natokeio_OG_LaCie_Vault"

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}

COLLECTIONS = [
    {
        "id": "01_OG_DnB_Southpaw",
        "src": "/media/kali/LaCie/MusaMAilma/Dnb/southpaw",
        "mode": "multi_chop",
        "offsets": [22.0, 58.0, 96.0, 145.0],
        "dur": 2.8,  # ~2 bars @ 172 BPM
        "af": "silenceremove=start_periods=1:start_threshold=-38dB,highpass=f=30,equalizer=f=65:width_type=o:width=1.1:g=1.8,equalizer=f=9500:width_type=o:width=1.4:g=1.6,alimiter=limit=0.95,afade=t=in:d=0.008,afade=t=out:st=2.65:d=0.12",
    },
    {
        "id": "02_90s_Rap_Gold",
        "src": "/media/kali/LaCie/MusaMAilma/100 Greatest Rap & Hip Hop Songs of the 90s",
        "mode": "multi_chop",
        "offsets": [12.0, 42.0, 78.0, 120.0],
        "dur": 2.6,  # ~1 bar @ 92 BPM
        "af": "silenceremove=start_periods=1:start_threshold=-38dB,highpass=f=30,lowpass=f=14500,equalizer=f=85:width_type=o:width=1.2:g=2.0,asoftclip=type=tanh:threshold=0.80,alimiter=limit=0.95,afade=t=in:d=0.008,afade=t=out:st=2.45:d=0.12",
    },
    {
        "id": "03_Splice_170_DnB_FLAC",
        "src": "/media/kali/LaCie/flipper_temp_backup/Splice/All Your Samples",
        "mode": "full_clean",
        "dur": 4.0,
        "af": "highpass=f=28,alimiter=limit=0.95",
    },
    {
        "id": "04_RJD2_Vinyl_Breaks",
        "src": "/media/kali/LaCie/MusaMAilma/RJD2",
        "mode": "multi_chop",
        "offsets": [15.0, 48.0, 88.0, 130.0],
        "dur": 2.6,
        "af": "silenceremove=start_periods=1:start_threshold=-38dB,highpass=f=32,lowpass=f=13500,acrusher=bits=12:mode=lin:aa=1,alimiter=limit=0.95,afade=t=in:d=0.008,afade=t=out:st=2.45:d=0.12",
    },
    {
        "id": "05_The_Metall_Riffs",
        "src": "/media/kali/LaCie/MusaMAilma/THE METALL!",
        "mode": "multi_chop",
        "offsets": [25.0, 75.0],
        "dur": 2.4,
        "af": "silenceremove=start_periods=1:start_threshold=-38dB,highpass=f=40,equalizer=f=2400:width_type=o:width=1.2:g=1.8,alimiter=limit=0.95,afade=t=in:d=0.008,afade=t=out:st=2.25:d=0.12",
    },
]


def read_cpu_temp_c() -> float:
    temps = []
    for hw in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if Path(hw, "name").read_text().strip() != "coretemp":
                continue
        except Exception:
            continue
        for p in glob.glob(os.path.join(hw, "temp*_input")):
            try:
                v = int(Path(p).read_text().strip()) / 1000.0
                if 15.0 < v < 115.0:
                    temps.append(v)
            except Exception:
                pass
    return max(temps) if temps else 0.0


def safe_slug(name: str, max_len: int = 28) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", Path(name).stem).strip("_")
    return (s[:max_len] or "Clip")


def extract_one(job):
    src, dst, ss, dur, af = job
    if dst.exists() and dst.stat().st_size > 4096:
        return dst
    cmd = ["nice", "-n", "10", "ffmpeg", "-y", "-v", "error"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.2f}"]
    cmd += [
        "-i",
        str(src),
        "-t",
        f"{dur:.2f}",
        "-af",
        af,
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    r = subprocess.run(cmd)
    if r.returncode == 0 and dst.exists() and dst.stat().st_size > 8192:
        return dst
    if dst.exists():
        dst.unlink(missing_ok=True)
    return None


def write_xpm(xpm_path: Path, prog_name: str, wav_files):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<MPCVObject>",
        "  <Version>",
        "    <File_Version>2.1</File_Version>",
        "    <Application>MPC-V</Application>",
        "    <Application_Version>3.10.1.0</Application_Version>",
        "    <Platform>Linux</Platform>",
        "  </Version>",
        '  <Program type="Drum">',
        f"    <ProgramName>{xml_escape(prog_name)}</ProgramName>",
        "    <ProgramPads>16</ProgramPads>",
        "    <Instruments>",
    ]
    for idx in range(16):
        pad_note = 36 + idx
        inst_num = pad_note + 1
        lines += [
            f'      <Instrument number="{inst_num}">',
            "        <CueBusEnable>False</CueBusEnable>",
            "        <AudioRoute>",
            "          <AudioRoute>0</AudioRoute>",
            "          <AudioRouteSubIndex>0</AudioRouteSubIndex>",
            "        </AudioRoute>",
            "        <Mono>True</Mono>",
            "        <Polyphony>1</Polyphony>",
            "        <MuteGroup>1</MuteGroup>",
            f"        <PadNote>{pad_note}</PadNote>",
            "        <Layers>",
            '          <Layer number="1">',
        ]
        if idx < len(wav_files):
            wf_path = wav_files[idx]
            try:
                with wave.open(str(wf_path), "rb") as wf:
                    nframes = wf.getnframes()
            except Exception:
                nframes = 44100
            sname = wf_path.stem
            lines += [
                "            <Active>True</Active>",
                "            <Volume>1.000000</Volume>",
                "            <Pan>0.500000</Pan>",
                "            <Pitch>0.000000</Pitch>",
                "            <TuneCoarse>0</TuneCoarse>",
                "            <TuneFine>0</TuneFine>",
                "            <OneShot>True</OneShot>",
                f"            <SampleName>{xml_escape(sname)}</SampleName>",
                f"            <SampleFile>{xml_escape(wf_path.name)}</SampleFile>",
                f"            <RootNote>{pad_note}</RootNote>",
                "            <SliceStart>0</SliceStart>",
                f"            <SliceEnd>{nframes}</SliceEnd>",
                "            <SliceLoop>0</SliceLoop>",
            ]
        else:
            lines.append("            <Active>False</Active>")
        lines += [
            "          </Layer>",
            "        </Layers>",
            "      </Instrument>",
        ]
    lines += ["    </Instruments>", "    <PadNoteMap>"]
    for idx in range(16):
        lines.append(f'      <Pad number="{idx + 1}" note="{36 + idx}"/>')
    lines += ["    </PadNoteMap>", "  </Program>", "</MPCVObject>"]
    xpm_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    total_clips = 0
    total_kits = 0
    peak_temp = 0.0

    for col in COLLECTIONS:
        src_dir = Path(col["src"])
        if not src_dir.exists():
            print(f"[SKIP] missing {src_dir}")
            continue
        files = sorted(
            p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        col_dir = OUT_ROOT / col["id"]
        col_dir.mkdir(parents=True, exist_ok=True)

        jobs = []
        idx_c = 1
        for f in files:
            slug = safe_slug(f.name)
            if col["mode"] == "full_clean":
                dst = col_dir / f"{idx_c:03d}_{slug}.wav"
                jobs.append((f, dst, None, col["dur"], col["af"]))
                idx_c += 1
            else:
                for k, ss in enumerate(col["offsets"], start=1):
                    dst = col_dir / f"{idx_c:04d}_{slug}_c{k}.wav"
                    jobs.append((f, dst, ss, col["dur"], col["af"]))
                    idx_c += 1

        produced = []
        # Process in thermal-guarded batches of 24 with 2 workers
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for i in range(0, len(jobs), 24):
                t = read_cpu_temp_c()
                if t > peak_temp:
                    peak_temp = t
                if t >= 80.0:
                    print(f"[THERMAL ABORT] CPU {t:.1f} C >= 80.0 C! Stopping safely.")
                    raise SystemExit(2)
                if t >= 75.0:
                    time.sleep(2.0)
                batch = jobs[i : i + 24]
                for res in ex.map(extract_one, batch):
                    if res is not None:
                        produced.append(res)

        produced.sort()
        total_clips += len(produced)

        # Group every 16 clips into a ready-to-load Bank A .xpm kit
        kits_here = 0
        for kit_idx in range(0, len(produced), 16):
            chunk = produced[kit_idx : kit_idx + 16]
            if len(chunk) < 8:
                continue
            kit_num = (kit_idx // 16) + 1
            xpm_name = f"{col['id']}_Kit_{kit_num:02d}.xpm"
            write_xpm(col_dir / xpm_name, f"{col['id']} #{kit_num:02d}", chunk)
            kits_here += 1
        total_kits += kits_here
        print(f"[{col['id']}] {len(produced)} clips | {kits_here} x 16-pad .xpm kits | peak CPU {peak_temp:.1f} C")

    print(f"HARVEST_DONE: {total_clips} WAV clips | {total_kits} .xpm kits | peak CPU {peak_temp:.1f} C")

    # Sync directly to MPC X SSD (/media/uker) if reachable
    ping = subprocess.run(["ping", "-c", "1", "-W", "1", "192.168.1.104"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if ping.returncode == 0:
        print(f"Syncing {OUT_ROOT} -> {MPC_HOST}:{MPC_DEST} ...")
        tar_p = subprocess.Popen(["tar", "-C", str(OUT_ROOT), "-cf", "-", "."], stdout=subprocess.PIPE)
        ssh_p = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", MPC_HOST, f'mkdir -p "{MPC_DEST}" && tar -C "{MPC_DEST}" -xf - && sync && du -sh "{MPC_DEST}"'],
            stdin=tar_p.stdout,
        )
        tar_p.stdout.close()
        ssh_p.wait()
        tar_p.wait()
        print("MPCX_SYNC_EXIT:", ssh_p.returncode)
    else:
        print("MPC X offline — vault saved locally on NVMe:", OUT_ROOT)


if __name__ == "__main__":
    main()
