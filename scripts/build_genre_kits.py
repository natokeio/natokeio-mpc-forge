#!/usr/bin/env python3
"""
Natokeio Genre Kit Forge — Builds 4 authentic 16-pad Akai MPC 3.x `.xpm` Drum Kits
(Memphis Rap Cassette, DnB Neurofunk, Boom Bap MPC60, Chicago House)
from real WAVs on the MPC X SSD, applies genre-accurate DSP (cassette tape,
12-bit MPC60 crunch, DnB punch, House club glue), and deploys straight to MPC X.
"""
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

MPC_HOST = "root@192.168.1.104"
REMOTE_DEST_UKER = "/media/uker/MPCX_Production_Library/Natokeio_Genre_Kits"
REMOTE_DEST_SD = "/sdcard/MPC Documents/Natokeio_Genre_Kits"

KITS = [
    {
        "id": "01_Memphis_Rap_Cassette",
        "prog_name": "Natokeio Memphis Cassette",
        "roots": [
            "/media/uker/6666Memphis_Import2025-26_[ProjectData]",
            "/media/uker/_Sample_Library/Anno_Domini_Beats_-_Anno_Domini_Drums_Scarebeatz_Edition_2",
        ],
        # Authentic 90s Memphis C-cassette: warm 80Hz bump, 10.5kHz tape rolloff, tape saturation, subtle -54dB hiss
        "af": "highpass=f=30,lowpass=f=10500,equalizer=f=85:width_type=o:width=1.2:g=2.5,acompressor=threshold=-16dB:ratio=3:attack=5:release=60,asoftclip=type=tanh:threshold=0.72,alimiter=limit=0.95",
        "slots": [
            ("01_Kick_Main", r"kik|kick"),
            ("02_808_Sub", r"808"),
            ("03_Snare_Main", r"snr|snare"),
            ("04_Clap_Rim", r"clap|rim|snap"),
            ("05_HiHat_Closed", r"hat|hh|chh"),
            ("06_HiHat_Open", r"open|ohh|hat"),
            ("07_Cowbell_808", r"cbell|cow|bell|perc"),
            ("08_Crash_Cym", r"crash|cym|ride|perc"),
            ("09_Kick_Alt", r"kik|kick"),
            ("10_808_Alt", r"808|bass"),
            ("11_Snare_Alt", r"snr|snare"),
            ("12_Vocal_Chant", r"vocal|vox|chant|drink|hey"),
            ("13_Memphis_Bell", r"bell|stab|dx|ep"),
            ("14_Dark_Key", r"ep|dx|piano|chord|synth"),
            ("15_Trap_Stab", r"stab|hit|fx"),
            ("16_Tape_FX", r"fx|vox|perc|bell"),
        ],
    },
    {
        "id": "02_DnB_Neurofunk",
        "prog_name": "Natokeio DnB Neurofunk",
        "roots": [
            "/media/uker/_Sample_Library/Black Octopus Sound - Blackwarp - Neurofunk Machinery Vol 2",
            "/media/uker/_Sample_Library/Industrial Strength - Chris Swiss Breakbeats",
        ],
        # Razor-sharp DnB: 32Hz HPF, 3.2kHz bite, 10kHz air, punchy comp + soft clip
        "af": "highpass=f=32,equalizer=f=65:width_type=o:width=1.0:g=2.0,equalizer=f=3200:width_type=o:width=1.2:g=2.0,equalizer=f=10000:width_type=o:width=1.4:g=2.2,acompressor=threshold=-14dB:ratio=3.5:attack=3:release=45,asoftclip=type=tanh:threshold=0.82,alimiter=limit=0.96",
        "slots": [
            ("01_Neuro_Kick", r"kick|kik"),
            ("02_Reese_Bass", r"bass|sub|reese"),
            ("03_Neuro_Snare", r"snare|snr"),
            ("04_Clap_Snap", r"clap|rim|snare"),
            ("05_HH_Closed", r"hat|hh"),
            ("06_HH_Open", r"open|hat|ride|cym"),
            ("07_Perc_Tech", r"perc|tom|shaker"),
            ("08_Crash_Cym", r"crash|cym|ride|fx"),
            ("09_Kick_Punch", r"kick|kik"),
            ("10_Bass_Stab", r"bass|reese|growl"),
            ("11_Snare_Crisp", r"snare|snr"),
            ("12_Break_Chop1", r"break|top|drum|loop"),
            ("13_Break_Chop2", r"break|drum|loop"),
            ("14_Synth_Stab", r"synth|stab|lead|pad"),
            ("15_FX_Impact", r"fx|riser|down|impact|sweep"),
            ("16_FX_Glitch", r"fx|glitch|vox|perc"),
        ],
    },
    {
        "id": "03_BoomBap_MPC60",
        "prog_name": "Natokeio BoomBap MPC60",
        "roots": [
            "/media/uker/_Sample_Library/Epic.Stock.Media.Iconic.Hip.Hop.Drums.Bundle.(SCENE)-DISCOVER",
            "/media/uker/_Sample_Library/Neptunian Drumz 1, 2+3",
        ],
        # Classic MPC60 12-bit warmth: gentle 12-bit quantize, 13.5kHz rolloff, midrange punch
        "af": "highpass=f=30,lowpass=f=13500,acrusher=bits=12:mode=lin:aa=1,equalizer=f=90:width_type=o:width=1.2:g=2.2,equalizer=f=2400:width_type=o:width=1.2:g=1.5,asoftclip=type=tanh:threshold=0.78,alimiter=limit=0.95",
        "slots": [
            ("01_Dusty_Kick", r"kick|kik"),
            ("02_Sub_Kick", r"808|bass|kick"),
            ("03_Crisp_Snare", r"snare|snr"),
            ("04_Vinyl_Clap", r"clap|rim"),
            ("05_Closed_Hat", r"hi.?hat|hat|hh"),
            ("06_Open_Hat", r"open|hat|cym"),
            ("07_MPC_Perc", r"perc|shaker|tom|conga"),
            ("08_Ride_Crash", r"ride|crash|cym"),
            ("09_Kick_Hard", r"kick|kik"),
            ("10_Snare_Snap", r"snare|snr"),
            ("11_Rimshot", r"rim|stick|clap|snare"),
            ("12_Hat_Swing", r"hat|hh"),
            ("13_Perc_Hit", r"perc|bell|tom"),
            ("14_Stab_Hit", r"stab|hit|brass|chord|fx"),
            ("15_Scratch_FX", r"fx|scratch|vox|vocal"),
            ("16_Bonus_Drum", r"kick|snare|perc"),
        ],
    },
    {
        "id": "04_Chicago_House",
        "prog_name": "Natokeio Chicago House",
        "roots": [
            "/media/uker/_Sample_Library/Cycles & Spots - Chicago House 2",
            "/media/uker/_Sample_Library/Cycles & Spots - Chicago House 3",
        ],
        # Club House glue: clean 32Hz HPF, punchy 70Hz, crisp 11kHz air
        "af": "highpass=f=32,equalizer=f=70:width_type=o:width=1.1:g=2.0,equalizer=f=11000:width_type=o:width=1.5:g=2.0,acompressor=threshold=-15dB:ratio=3:attack=6:release=60,alimiter=limit=0.96",
        "slots": [
            ("01_909_Kick", r"kick"),
            ("02_House_Bass", r"bass"),
            ("03_House_Snare", r"snare"),
            ("04_House_Clap", r"clap"),
            ("05_House_Hat", r"hihat|hat"),
            ("06_Tamb_Shake", r"tamb|shaker|hat"),
            ("07_House_Rim", r"rim|perc"),
            ("08_House_Perc", r"perc|shaker|tamb"),
            ("09_Kick_Alt", r"kick"),
            ("10_Acid_303", r"acid|bass"),
            ("11_Clap_Alt", r"clap|snare"),
            ("12_House_Chord", r"chord"),
            ("13_House_String", r"string|pad"),
            ("14_House_Melody", r"melody|synth"),
            ("15_Bass_Alt", r"bass|acid"),
            ("16_Chord_Alt", r"chord|melody|string"),
        ],
    },
]


def ssh_list_wavs(roots):
    quoted = " ".join(f'"{r}"' for r in roots)
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        MPC_HOST,
        f'find {quoted} -type f -iname "*.wav" 2>/dev/null | head -n 600',
    ]
    out = subprocess.check_output(cmd, text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def pick_16(wavs, slots):
    used = set()
    picked = []
    for label, pattern in slots:
        rx = re.compile(pattern, re.IGNORECASE)
        chosen = None
        # Prefer shorter / one-shot filenames first
        for w in wavs:
            if w in used:
                continue
            base = os.path.basename(w)
            if rx.search(base):
                chosen = w
                break
        if chosen is None:
            for w in wavs:
                if w not in used and rx.search(w):
                    chosen = w
                    break
        if chosen is None:
            for w in wavs:
                if w not in used:
                    chosen = w
                    break
        if chosen:
            used.add(chosen)
            picked.append((label, chosen))
    return picked


def generate_xpm(prog_name, entries):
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
        # MPC Drum Program Bank A (Pads A01-A16) = MIDI notes 36..51 = Instrument 37..52 (1-based)
        pad_note = 36 + idx
        inst_num = pad_note + 1
        # MuteGroup 1 for 808/Bass pads (1,9), MuteGroup 2 for Hi-Hat pads (4,5)
        mute_grp = 1 if idx in (1, 9) else (2 if idx in (4, 5) else 0)
        lines += [
            f'      <Instrument number="{inst_num}">',
            "        <CueBusEnable>False</CueBusEnable>",
            "        <AudioRoute>",
            "          <AudioRoute>0</AudioRoute>",
            "          <AudioRouteSubIndex>0</AudioRouteSubIndex>",
            "        </AudioRoute>",
            "        <Mono>True</Mono>",
            "        <Polyphony>1</Polyphony>",
            f"        <MuteGroup>{mute_grp}</MuteGroup>",
            f"        <PadNote>{pad_note}</PadNote>",
            "        <Layers>",
            '          <Layer number="1">',
        ]
        if idx < len(entries):
            sname, fname, nframes = entries[idx]
            lines += [
                "            <Active>True</Active>",
                "            <Volume>1.000000</Volume>",
                "            <Pan>0.500000</Pan>",
                "            <Pitch>0.000000</Pitch>",
                "            <TuneCoarse>0</TuneCoarse>",
                "            <TuneFine>0</TuneFine>",
                "            <OneShot>True</OneShot>",
                f"            <SampleName>{xml_escape(sname)}</SampleName>",
                f"            <SampleFile>{xml_escape(fname)}</SampleFile>",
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
    lines += [
        "    </Instruments>",
        "    <PadNoteMap>",
    ]
    for idx in range(16):
        lines.append(f'      <Pad number="{idx + 1}" note="{36 + idx}"/>')
    lines += [
        "    </PadNoteMap>",
        "  </Program>",
        "</MPCVObject>",
    ]
    return "\n".join(lines) + "\n"


def main():
    with tempfile.TemporaryDirectory(prefix="natokeio_kits_") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "Natokeio_Genre_Kits"
        out_root.mkdir()

        for kit in KITS:
            wavs = ssh_list_wavs(kit["roots"])
            picked = pick_16(wavs, kit["slots"])
            kit_dir = out_root / kit["id"]
            kit_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{kit['id']}] found {len(wavs)} wavs, picked {len(picked)}")

            # Fetch selected WAVs from MPC X in a single tar stream
            raw_dir = tmp_path / ("raw_" + kit["id"])
            raw_dir.mkdir()
            remote_list = "\n".join(p[1] for p in picked) + "\n"
            fetch = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", MPC_HOST, "tar -T - -cf - 2>/dev/null"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            untar = subprocess.Popen(["tar", "-C", str(raw_dir), "-xf", "-"], stdin=fetch.stdout)
            fetch.stdin.write(remote_list.encode())
            fetch.stdin.close()
            fetch.stdout.close()
            untar.wait()
            fetch.wait()

            entries = []
            for label, remote_path in picked:
                local_src = raw_dir / remote_path.lstrip("/")
                if not local_src.exists():
                    continue
                fname = f"{label}.wav"
                dst_wav = kit_dir / fname
                # Trim max 3.5s for clean one-shot + apply authentic genre DSP (44.1kHz 16-bit stereo WAV)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(local_src),
                        "-t",
                        "3.5",
                        "-af",
                        kit["af"],
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s16le",
                        str(dst_wav),
                    ],
                    check=True,
                )
                with wave.open(str(dst_wav), "rb") as wf:
                    nframes = wf.getnframes()
                entries.append((label, fname, nframes))

            xpm_path = kit_dir / f"{kit['id']}.xpm"
            xpm_path.write_text(generate_xpm(kit["prog_name"], entries), encoding="utf-8")
            print(f"  -> built {xpm_path.name} ({len(entries)} pads)")

        # Deploy all 4 kits directly to MPC X (both /media/uker SSD and /sdcard Internal)
        tar_proc = subprocess.Popen(
            ["tar", "-C", str(out_root), "-cf", "-", "."],
            stdout=subprocess.PIPE,
        )
        remote_cmd = (
            f'mkdir -p "{REMOTE_DEST_UKER}" "{REMOTE_DEST_SD}" && '
            f'tar -C "{REMOTE_DEST_UKER}" -xf - && '
            f'cp -r "{REMOTE_DEST_UKER}/." "{REMOTE_DEST_SD}/" && '
            f'chown -R 1000:1000 "{REMOTE_DEST_SD}" && '
            f'sync && ls -lh "{REMOTE_DEST_UKER}"'
        )
        ssh_proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", MPC_HOST, remote_cmd], stdin=tar_proc.stdout)
        tar_proc.stdout.close()
        ssh_proc.wait()
        tar_proc.wait()
        if ssh_proc.returncode != 0:
            raise SystemExit(ssh_proc.returncode)
        print("DEPLOY_OK")


if __name__ == "__main__":
    main()
