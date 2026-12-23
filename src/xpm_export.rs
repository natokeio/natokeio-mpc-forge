use crate::groove_matcher::{MatchedKit, MpcFilterType};
use crate::slicer::BassSlice;
use std::path::Path;

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Converts filter cutoff Hz (`20..20000 Hz`) to normalized Akai MPC `<Cutoff>` (`0.0..=1.0`, log scale).
pub fn hz_to_mpc_cutoff(hz: f32) -> f32 {
    let f = hz.clamp(20.0, 20_000.0);
    ((f / 20.0).ln() / (20_000.0_f32 / 20.0).ln()).clamp(0.0, 1.0)
}

/// Generates a valid Akai MPC 3.x `<Program type="Drum">` `.xpm` XML mapping up to 16
/// sliced bass WAVs onto Pads A01–A16 (MIDI notes 36–51) with MuteGroup 1 for clean bass choke.
pub fn generate_drum_xpm(program_name: &str, slices: &[BassSlice]) -> String {
    let prog = xml_escape(program_name);
    let mut xml = String::with_capacity(8192);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<MPCVObject>\n");
    xml.push_str("  <Version>\n");
    xml.push_str("    <File_Version>2.1</File_Version>\n");
    xml.push_str("    <Application>MPC-V</Application>\n");
    xml.push_str("    <Application_Version>3.4.0.0</Application_Version>\n");
    xml.push_str("    <Platform>Linux</Platform>\n");
    xml.push_str("  </Version>\n");
    xml.push_str("  <Program type=\"Drum\">\n");
    xml.push_str(&format!("    <ProgramName>{}</ProgramName>\n", prog));
    xml.push_str("    <ProgramPads>16</ProgramPads>\n");
    xml.push_str("    <Instruments>\n");

    for pad_idx in 0..16usize {
        let inst_num = pad_idx + 1;
        let pad_note = 36 + pad_idx;
        xml.push_str(&format!("      <Instrument number=\"{}\">\n", inst_num));
        xml.push_str("        <CueBusEnable>False</CueBusEnable>\n");
        xml.push_str("        <AudioRoute>\n");
        xml.push_str("          <AudioRoute>0</AudioRoute>\n");
        xml.push_str("          <AudioRouteSubIndex>0</AudioRouteSubIndex>\n");
        xml.push_str("        </AudioRoute>\n");
        xml.push_str("        <Mono>True</Mono>\n");
        xml.push_str("        <Polyphony>1</Polyphony>\n");
        xml.push_str("        <MuteGroup>1</MuteGroup>\n");
        xml.push_str(&format!("        <PadNote>{}</PadNote>\n", pad_note));
        xml.push_str("        <Layers>\n");

        if let Some(slice) = slices.get(pad_idx) {
            let sample_name = xml_escape(&slice.sample_name);
            let file_name = slice
                .file_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&slice.sample_name);
            let file_escaped = xml_escape(file_name);
            let fine_tune = (-slice.pitch.cents_offset).round() as i32;

            xml.push_str("          <Layer number=\"1\">\n");
            xml.push_str("            <Active>True</Active>\n");
            xml.push_str("            <Volume>1.000000</Volume>\n");
            xml.push_str("            <Pan>0.500000</Pan>\n");
            xml.push_str("            <Pitch>0.000000</Pitch>\n");
            xml.push_str("            <TuneCoarse>0</TuneCoarse>\n");
            xml.push_str(&format!("            <TuneFine>{}</TuneFine>\n", fine_tune));
            xml.push_str("            <OneShot>True</OneShot>\n");
            xml.push_str(&format!(
                "            <SampleName>{}</SampleName>\n",
                sample_name
            ));
            xml.push_str(&format!(
                "            <SampleFile>{}</SampleFile>\n",
                file_escaped
            ));
            xml.push_str(&format!(
                "            <RootNote>{}</RootNote>\n",
                slice.pitch.midi_note
            ));
            xml.push_str("            <SliceStart>0</SliceStart>\n");
            xml.push_str(&format!(
                "            <SliceEnd>{}</SliceEnd>\n",
                slice.num_frames
            ));
            xml.push_str("            <SliceLoop>0</SliceLoop>\n");
            xml.push_str("          </Layer>\n");
        } else {
            xml.push_str("          <Layer number=\"1\">\n");
            xml.push_str("            <Active>False</Active>\n");
            xml.push_str("            <SampleName></SampleName>\n");
            xml.push_str("          </Layer>\n");
        }

        xml.push_str("        </Layers>\n");
        xml.push_str("      </Instrument>\n");
    }

    xml.push_str("    </Instruments>\n");
    xml.push_str("  </Program>\n");
    xml.push_str("</MPCVObject>\n");
    xml
}

/// Step C: Generates an Akai MPC 3.x `<Program type="Drum">` `.xpm` directly from a `MatchedKit`,
/// injecting computed `<TuneCoarse>`, `<TuneFine>`, `<FilterType>`, `<Cutoff>`, `<Resonance>`,
/// and `<Decay>` envelope values into each `<Instrument>` block.
pub fn generate_matched_kit_xpm(program_name: &str, kit: &MatchedKit) -> String {
    let prog = xml_escape(program_name);
    let mut xml = String::with_capacity(12288);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<MPCVObject>\n");
    xml.push_str("  <Version>\n");
    xml.push_str("    <File_Version>2.1</File_Version>\n");
    xml.push_str("    <Application>MPC-V</Application>\n");
    xml.push_str("    <Application_Version>3.10.1.0</Application_Version>\n");
    xml.push_str("    <Platform>Linux</Platform>\n");
    xml.push_str("  </Version>\n");
    xml.push_str("  <Program type=\"Drum\">\n");
    xml.push_str(&format!("    <ProgramName>{}</ProgramName>\n", prog));
    xml.push_str("    <ProgramPads>16</ProgramPads>\n");
    xml.push_str("    <Instruments>\n");

    for pad_idx in 0..16usize {
        let inst_num = pad_idx + 1;
        let pad_note = 36 + pad_idx;
        xml.push_str(&format!("      <Instrument number=\"{}\">\n", inst_num));
        xml.push_str("        <CueBusEnable>False</CueBusEnable>\n");
        xml.push_str("        <Mono>True</Mono>\n");
        xml.push_str("        <Polyphony>1</Polyphony>\n");
        xml.push_str(&format!("        <PadNote>{}</PadNote>\n", pad_note));

        if let Some(pad) = kit.pads.get(pad_idx) {
            let sample_name = xml_escape(&pad.sample_name);
            let sample_file = xml_escape(&pad.sample_file);
            let filter_type_id = match pad.filter_type {
                MpcFilterType::Off => 0,
                MpcFilterType::LowPass => 1,
                MpcFilterType::BandPass => 2,
                MpcFilterType::HighPass => 3,
            };
            let norm_cutoff = hz_to_mpc_cutoff(pad.cutoff_hz);
            let norm_decay = (pad.decay_ms / 1000.0).clamp(0.01, 1.0);

            xml.push_str(&format!(
                "        <FilterType>{}</FilterType>\n",
                filter_type_id
            ));
            xml.push_str(&format!("        <Cutoff>{:.6}</Cutoff>\n", norm_cutoff));
            xml.push_str(&format!(
                "        <CutoffHz>{:.1}</CutoffHz>\n",
                pad.cutoff_hz
            ));
            xml.push_str(&format!(
                "        <Resonance>{:.6}</Resonance>\n",
                pad.resonance
            ));
            xml.push_str("        <VolumeAttack>0.000000</VolumeAttack>\n");
            xml.push_str(&format!("        <Decay>{:.6}</Decay>\n", norm_decay));
            xml.push_str(&format!(
                "        <VolumeDecay>{:.6}</VolumeDecay>\n",
                norm_decay
            ));
            xml.push_str(&format!(
                "        <Swing>{:.4}</Swing>\n",
                pad.swing
            ));
            xml.push_str("        <Layers>\n");
            xml.push_str("          <Layer number=\"1\">\n");
            xml.push_str("            <Active>True</Active>\n");
            xml.push_str("            <Volume>1.000000</Volume>\n");
            xml.push_str("            <Pan>0.500000</Pan>\n");
            xml.push_str(&format!(
                "            <TuneCoarse>{}</TuneCoarse>\n",
                pad.tune_coarse
            ));
            xml.push_str(&format!(
                "            <TuneFine>{}</TuneFine>\n",
                pad.tune_fine
            ));
            xml.push_str("            <OneShot>True</OneShot>\n");
            xml.push_str(&format!(
                "            <SampleName>{}</SampleName>\n",
                sample_name
            ));
            xml.push_str(&format!(
                "            <SampleFile>{}</SampleFile>\n",
                sample_file
            ));
            xml.push_str(&format!(
                "            <RootNote>{}</RootNote>\n",
                pad.root_midi_note
            ));
            xml.push_str("            <SliceStart>0</SliceStart>\n");
            xml.push_str(&format!(
                "            <SliceEnd>{}</SliceEnd>\n",
                pad.num_frames
            ));
            xml.push_str("          </Layer>\n");
            xml.push_str("        </Layers>\n");
        } else {
            xml.push_str("        <FilterType>0</FilterType>\n");
            xml.push_str("        <Cutoff>1.000000</Cutoff>\n");
            xml.push_str("        <Resonance>0.000000</Resonance>\n");
            xml.push_str("        <Decay>0.500000</Decay>\n");
            xml.push_str("        <Layers>\n");
            xml.push_str("          <Layer number=\"1\">\n");
            xml.push_str("            <Active>False</Active>\n");
            xml.push_str("            <SampleName></SampleName>\n");
            xml.push_str("          </Layer>\n");
            xml.push_str("        </Layers>\n");
        }

        xml.push_str("      </Instrument>\n");
    }

    xml.push_str("    </Instruments>\n");
    xml.push_str("  </Program>\n");
    xml.push_str("</MPCVObject>\n");
    xml
}

/// Generates a valid Akai MPC 3.x `<Program type="Keygroup">` `.xpm` XML for chromatic
/// bass playback across MIDI notes 0–127, tuned to concert pitch using the detected root note
/// and fine cents offset.
pub fn generate_keygroup_xpm(program_name: &str, root_slice: &BassSlice) -> String {
    let prog = xml_escape(program_name);
    let sample_name = xml_escape(&root_slice.sample_name);
    let file_name = root_slice
        .file_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&root_slice.sample_name);
    let file_escaped = xml_escape(file_name);
    let fine_tune = (-root_slice.pitch.cents_offset).round() as i32;

    let mut xml = String::with_capacity(4096);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<MPCVObject>\n");
    xml.push_str("  <Version>\n");
    xml.push_str("    <File_Version>2.1</File_Version>\n");
    xml.push_str("    <Application>MPC-V</Application>\n");
    xml.push_str("    <Application_Version>3.4.0.0</Application_Version>\n");
    xml.push_str("    <Platform>Linux</Platform>\n");
    xml.push_str("  </Version>\n");
    xml.push_str("  <Program type=\"Keygroup\">\n");
    xml.push_str(&format!("    <ProgramName>{}</ProgramName>\n", prog));
    xml.push_str("    <KeygroupNumKeygroups>1</KeygroupNumKeygroups>\n");
    xml.push_str("    <KeygroupPitchBendRange>2</KeygroupPitchBendRange>\n");
    xml.push_str("    <Instruments>\n");
    xml.push_str("      <Instrument number=\"1\">\n");
    xml.push_str("        <CueBusEnable>False</CueBusEnable>\n");
    xml.push_str("        <Mono>True</Mono>\n");
    xml.push_str("        <Polyphony>1</Polyphony>\n");
    xml.push_str("        <LowNote>0</LowNote>\n");
    xml.push_str("        <HighNote>127</HighNote>\n");
    xml.push_str("        <IgnoreBaseNote>False</IgnoreBaseNote>\n");
    xml.push_str("        <Layers>\n");
    xml.push_str("          <Layer number=\"1\">\n");
    xml.push_str("            <Active>True</Active>\n");
    xml.push_str("            <Volume>1.000000</Volume>\n");
    xml.push_str("            <Pan>0.500000</Pan>\n");
    xml.push_str("            <Pitch>0.000000</Pitch>\n");
    xml.push_str("            <TuneCoarse>0</TuneCoarse>\n");
    xml.push_str(&format!("            <TuneFine>{}</TuneFine>\n", fine_tune));
    xml.push_str("            <OneShot>False</OneShot>\n");
    xml.push_str(&format!(
        "            <SampleName>{}</SampleName>\n",
        sample_name
    ));
    xml.push_str(&format!(
        "            <SampleFile>{}</SampleFile>\n",
        file_escaped
    ));
    xml.push_str(&format!(
        "            <RootNote>{}</RootNote>\n",
        root_slice.pitch.midi_note
    ));
    xml.push_str("            <SliceStart>0</SliceStart>\n");
    xml.push_str(&format!(
        "            <SliceEnd>{}</SliceEnd>\n",
        root_slice.num_frames
    ));
    xml.push_str("            <SliceLoop>0</SliceLoop>\n");
    xml.push_str("          </Layer>\n");
    xml.push_str("        </Layers>\n");
    xml.push_str("      </Instrument>\n");
    xml.push_str("    </Instruments>\n");
    xml.push_str("  </Program>\n");
    xml.push_str("</MPCVObject>\n");
    xml
}

/// Writes an `.xpm` XML file to disk after validating its structure.
pub fn write_xpm_file(path: &Path, xml: &str) -> Result<(), String> {
    validate_xpm_xml(xml)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
        }
    }
    std::fs::write(path, xml)
        .map_err(|e| format!("Failed to write XPM {}: {}", path.display(), e))
}

/// Validates Akai MPC `.xpm` XML structural integrity.
pub fn validate_xpm_xml(xml: &str) -> Result<(), String> {
    if !xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>") {
        return Err("Missing XML declaration".to_string());
    }
    for req in [
        "<MPCVObject>",
        "</MPCVObject>",
        "<Version>",
        "</Version>",
        "<ProgramName>",
        "</ProgramName>",
        "<Instruments>",
        "</Instruments>",
        "</Program>",
    ] {
        if !xml.contains(req) {
            return Err(format!("Missing required XPM tag {}", req));
        }
    }
    let is_drum = xml.contains("<Program type=\"Drum\">");
    let is_keygroup = xml.contains("<Program type=\"Keygroup\">");
    if is_drum == is_keygroup {
        return Err("XPM must declare exactly one Program type (Drum or Keygroup)".to_string());
    }
    if is_drum && !xml.contains("<Instrument number=\"16\">") {
        return Err("Drum XPM must define 16 pad instruments".to_string());
    }
    if is_keygroup
        && (!xml.contains("<LowNote>0</LowNote>") || !xml.contains("<HighNote>127</HighNote>"))
    {
        return Err("Keygroup XPM must define chromatic LowNote/HighNote range".to_string());
    }
    Ok(())
}
