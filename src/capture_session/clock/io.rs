//! File-backed clock processing of saved raw capture journals.

use super::CaptureClockProvenance;
use crate::capture_session::record::{
    CaptureBassAnchorPass, CaptureCalibration, CaptureLoopbackTake, CaptureProbePass,
    RawCaptureManifest, RawCaptureStatus, RawCaptureTake,
};
use crate::capture_session::{CaptureSessionPlan, protocol::CaptureStimulusLayout};
use crate::recording_helpers::save_recording_session_json;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Component, Path};

/// One processed audio artifact and the clock evidence governing its use.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClockProcessedTake {
    /// Original take metadata; original samples remain in the raw directory.
    pub raw: RawCaptureTake,
    /// Audio artifact relative to the processed output directory.
    pub audio_file: String,
    /// Per-take clock provenance; absent bounds force magnitude-only use.
    pub clock: CaptureClockProvenance,
    /// Calibrated magnitude and raw-input quality evidence, when processed.
    #[serde(default)]
    pub analysis: Option<crate::capture_session::analysis::CaptureAnalysisReport>,
}

/// Clock-stage output with magnitude analysis and incomplete measurement QA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClockProcessedManifest {
    /// Frozen bench correction retained with its exact-byte identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localization_calibration: Option<crate::capture_session::record::CaptureFileSnapshot>,
    /// Clock-processing schema version.
    pub version: u32,
    /// Original geometry, gains, routes, and timing-reference survey.
    pub plan: CaptureSessionPlan,
    /// Acquisition lifecycle copied from the immutable raw parent journal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_status: Option<RawCaptureStatus>,
    /// Exact take identities selected for the canonical source/microphone matrix.
    /// Absent means no import-ready projection was requested or is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_take_ids: Option<Vec<String>>,
    /// Microphone backing measured-IR declarations; the first plan
    /// microphone when absent (legacy reports predate the selector).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir_microphone: Option<String>,
    /// Timing-chirp output route copied from the raw journal; absent in
    /// legacy reports that predate the stored route.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_reference_output_channel: Option<u16>,
    /// Filename of the byte-for-byte raw acquisition journal retained in this bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_inventory_file: Option<String>,
    /// Stimulus-clock sweep and chirp positions.
    pub stimulus: CaptureStimulusLayout,
    /// Calibration snapshots copied and verified against acquisition hashes.
    pub calibrations: Vec<CaptureCalibration>,
    /// Corrected or magnitude-only takes, each with explicit provenance.
    pub takes: Vec<ClockProcessedTake>,
    /// Remaining stages; clock correction alone is not complete measurement QA.
    pub pending_processing: Vec<String>,
    /// Completed probe pass copied from the raw journal, when declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_pass: Option<CaptureProbePass>,
    /// Completed anchor pass copied from the raw journal, when declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bass_anchor_pass: Option<CaptureBassAnchorPass>,
    /// Loopback takes copied from the raw journal, when the plan declares CTC.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loopback_files: Vec<CaptureLoopbackTake>,
    /// CTC fragment filename, when CTC assembly ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctc_measurements: Option<String>,
    /// Assembled CTC files for handoff inventory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ctc_files: Vec<String>,
    /// Canonical `RoomEQ` manifest, present only when every magnitude take is available.
    #[serde(default)]
    pub recording_manifest: Option<String>,
    /// Per-source arrival candidates and conditional compact-array directions.
    #[serde(default)]
    pub reflection_reports: Vec<crate::capture_session::reflections::CaptureReflectionReport>,
    /// Session range matrix with its time-origin evidence, when localized.
    #[serde(default)]
    pub localization_report: Option<crate::capture_session::localization::LocalizationReport>,
}

pub(crate) fn artifact(root: &Path, name: &str) -> Result<std::path::PathBuf, String> {
    if !autoeq_core::capture_handoff::portable_capture_filename(name) {
        return Err("capture artifact paths must be portable relative filenames".into());
    }
    let mut components = Path::new(name).components();
    if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some() {
        return Err("capture artifact paths must be single relative filenames".into());
    }
    // Canonicalize both sides so symlinked parents (macOS temporary
    // directories, user aliases) compare equal instead of false-rejecting.
    let root = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve capture directory: {e}"))?;
    let path = root
        .join(name)
        .canonicalize()
        .map_err(|e| format!("cannot resolve capture artifact {name}: {e}"))?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err("capture artifact is outside the session directory or is not a file".into());
    }
    Ok(path)
}

fn bounded_read(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    crate::artifacts::read_file(path, limit)
}

pub(crate) fn read_wave(path: &Path, rate: u32, frames: usize) -> Result<Vec<f32>, String> {
    if frames == 0 || frames > 16_000_000 {
        return Err("invalid capture wave length".into());
    }
    let mut reader =
        hound::WavReader::new(std::io::BufReader::new(crate::artifacts::open_read(path)?))
            .map_err(|e| format!("cannot read capture WAV: {e}"))?;
    let spec = reader.spec();
    if spec.channels != 1
        || spec.sample_rate != rate
        || spec.bits_per_sample != 32
        || spec.sample_format != hound::SampleFormat::Float
        || reader.duration() as usize != frames
    {
        return Err(
            "capture WAV rate, channel count, format, or length disagrees with the journal".into(),
        );
    }
    let samples = reader
        .samples::<f32>()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if samples.iter().any(|s| !s.is_finite()) {
        return Err("capture WAV contains non-finite samples".into());
    }
    Ok(samples)
}

/// One-line timing-reference accounting for process reporting.
///
/// Names the chirp output route and whether all takes share one reference
/// identity. Mixed or missing identities forbid coherent use; the summary
/// says so instead of naming a representative take.
#[must_use]
pub fn timing_reference_summary(report: &ClockProcessedManifest) -> String {
    let route = report
        .timing_reference_output_channel
        .map_or("unknown route (legacy report)".into(), |channel| {
            format!("output channel {channel}")
        });
    let mut identities: Vec<&str> = report
        .takes
        .iter()
        .filter_map(|take| take.clock.reference_id.as_deref())
        .collect();
    identities.sort_unstable();
    identities.dedup();
    let identified = report
        .takes
        .iter()
        .filter(|take| take.clock.reference_id.is_some())
        .count();
    if identities.len() == 1 && identified == report.takes.len() && !report.takes.is_empty() {
        format!(
            "timing reference '{}' shared by {}/{} takes on {}",
            identities[0],
            report.takes.len(),
            report.takes.len(),
            route
        )
    } else {
        format!(
            "no shared timing reference ({} of {} takes carry an identity) on {}; arrival-aligned takes forbid coherent use",
            identified,
            report.takes.len(),
            route
        )
    }
}

/// Per-take |skew| above which the run warns: corrected, but large
/// enough to suspect an unstable clock (e.g. a USB-derived UMIK-1 clock)
/// rather than ordinary crystal error.
const CLOCK_SKEW_SEVERE_PPM: f64 = 100.0;

/// Take-to-take skew spread above which the run warns of clock wander:
/// per-take correction assumes the rate is stable within each take, so
/// wandering rates (UMIK-1 on a noisy USB clock) deserve review even
/// when every take corrected.
pub(crate) const CLOCK_SKEW_SPREAD_PPM: f64 = 100.0;

/// One clock-fit line per processed take, in take order.
#[must_use]
pub fn clock_skew_lines(report: &ClockProcessedManifest) -> Vec<String> {
    report
        .takes
        .iter()
        .map(|take| {
            let skew = take
                .clock
                .skew_ppm
                .filter(|value| value.is_finite())
                .map_or("skew unknown".to_string(), |ppm| {
                    format!("skew {ppm:+.1} ppm")
                });
            let basis = match take.clock.basis {
                super::CaptureClockBasis::Uncorrected => "uncorrected",
                super::CaptureClockBasis::ArrivalAligned => "arrival-aligned",
                super::CaptureClockBasis::FixedAcousticReference => "fixed-acoustic-reference",
            };
            let mut line = format!(
                "take {} ({}): {skew}, {}, {basis}",
                take.raw.take_id, take.raw.microphone_id, take.clock.correction_applied,
            );
            if let Some(reason) = take.clock.magnitude_only_reason.as_deref() {
                let _ = write!(line, "; magnitude-only: {reason}");
            }
            line
        })
        .collect()
}

/// Run-level clock warnings: severe per-take skew, take-to-take wander,
/// and magnitude-only takes. Empty when every take corrected quietly.
#[must_use]
pub fn clock_skew_warnings(report: &ClockProcessedManifest) -> Vec<String> {
    let mut warnings = Vec::new();
    // Wander is variation of one device's clock over time. Pooling skews
    // across input devices measures fixed inter-device crystal offsets
    // instead: two stable devices at +90/-90 ppm would read as 180 ppm
    // of "instability" even though each take is corrected with its own
    // fit and shorter takes cannot change a fixed offset.
    let mut skews_by_device: std::collections::BTreeMap<&str, Vec<f64>> =
        std::collections::BTreeMap::new();
    for take in &report.takes {
        if let Some(reason) = take.clock.magnitude_only_reason.as_deref() {
            warnings.push(format!(
                "take {} is magnitude-only: {reason}",
                take.raw.take_id
            ));
        }
        if let Some(ppm) = take.clock.skew_ppm.filter(|value| value.is_finite()) {
            skews_by_device
                .entry(take.raw.device_id.as_str())
                .or_default()
                .push(ppm);
            if ppm.abs() > CLOCK_SKEW_SEVERE_PPM {
                warnings.push(format!(
                    "take {} skew {ppm:+.1} ppm exceeds {CLOCK_SKEW_SEVERE_PPM:.0} ppm — corrected, but verify the clock is stable",
                    take.raw.take_id
                ));
            }
        }
    }
    let worst_spread = skews_by_device
        .values()
        .filter(|skews| skews.len() >= 2)
        .map(|skews| {
            skews.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
                - skews.iter().fold(f64::INFINITY, |a, &b| a.min(b))
        })
        .fold(0.0_f64, f64::max);
    if worst_spread > CLOCK_SKEW_SPREAD_PPM {
        warnings.push(format!(
            "clock skew wanders {worst_spread:.0} ppm across takes (>{CLOCK_SKEW_SPREAD_PPM:.0} ppm) — suspect USB-clock instability; prefer shorter takes, more repeats, or a single-clock rig"
        ));
    }
    warnings
}

/// Process saved captures without opening audio devices or altering raw takes.
///
/// `output_directory` must not exist. Invalid timing markers preserve raw samples
/// as magnitude-only artifacts. Missing/corrupt files fail before claiming a
/// completed processing report. Completed takes in cancelled sessions are usable.
///
/// # Errors
/// Rejects invalid journals, paths, calibration hashes, WAV metadata, and I/O errors.
pub fn process_capture_session(
    raw_directory: &Path,
    output_directory: &Path,
) -> Result<ClockProcessedManifest, String> {
    process_capture_session_with_selection(raw_directory, output_directory, &[])
}

/// Offline projection controls for processed capture bundles.
///
/// Single-plan discipline: subs and mains for joint optimization must
/// come from one plan/process run. `RoomEQ` GD-Opt requires exact
/// response-grid equality across channels and skips otherwise; process
/// time records a `joint_optimization` warning when the analyzed takes
/// in this run diverge.
#[derive(Debug, Clone, Default)]
pub struct ProcessOptions {
    /// Explicit take IDs; empty keeps legacy single-repeat behavior.
    pub selected_take_ids: Vec<String>,
    /// Microphone backing measured-IR declarations; the first plan
    /// microphone when absent.
    pub ir_microphone: Option<String>,
}

/// Process saved captures and project exactly one explicit take per planned
/// source/microphone pair when selection is required.
///
/// An empty selection keeps legacy behavior only for a complete one-repeat
/// parent. Repeated or partial parents still receive diagnostic processing,
/// but cannot produce an import-ready configuration without an explicit matrix.
/// No audio devices are opened and no repeated responses are averaged.
///
/// # Errors
/// Returns an error if the raw session or selection is invalid, or processing or output I/O fails.
pub fn process_capture_session_with_selection(
    raw_directory: &Path,
    output_directory: &Path,
    selected_take_ids: &[String],
) -> Result<ClockProcessedManifest, String> {
    process_capture_session_with_options(
        raw_directory,
        output_directory,
        &ProcessOptions {
            selected_take_ids: selected_take_ids.to_vec(),
            ir_microphone: None,
        },
    )
}

/// Process saved captures with explicit projection controls.
///
/// Behaves like [`process_capture_session_with_selection`] and additionally
/// resolves which microphone backs the measured-IR declarations. An unknown
/// microphone ID is refused before any artifact is written.
///
/// # Errors
/// Returns an error if session validation, take selection, artifact processing, or output I/O fails.
#[expect(
    clippy::too_many_lines,
    reason = "Keep the ordered acquisition and artifact-processing phases together so cleanup and provenance remain explicit."
)]
pub fn process_capture_session_with_options(
    raw_directory: &Path,
    output_directory: &Path,
    options: &ProcessOptions,
) -> Result<ClockProcessedManifest, String> {
    let root = raw_directory
        .canonicalize()
        .map_err(|e| format!("cannot open raw capture directory: {e}"))?;
    let raw_journal_bytes = bounded_read(&artifact(&root, "capture-raw.json")?, 2_097_152)?;
    let mut manifest: RawCaptureManifest = serde_json::from_slice(&raw_journal_bytes)
        .map_err(|e| format!("cannot parse raw capture journal: {e}"))?;
    crate::capture_session::record::validate_acquisition_checkpoint(&manifest)?;
    if manifest.version != 1
        || manifest.status == RawCaptureStatus::Capturing
        || manifest.takes.is_empty()
    {
        return Err(
            "raw capture must have a supported, terminal journal with completed takes".into(),
        );
    }
    let session = manifest
        .plan
        .clone()
        .validate()
        .map_err(|e| e.to_string())?;
    let ir_microphone = match &options.ir_microphone {
        None => session
            .plan()
            .microphones
            .first()
            .map(|microphone| microphone.id.clone()),
        Some(id)
            if session
                .plan()
                .microphones
                .iter()
                .any(|microphone| &microphone.id == id) =>
        {
            Some(id.clone())
        }
        Some(id) => return Err(format!("unknown IR microphone: {id}")),
    };
    normalize_legacy_take_ids(&mut manifest)?;
    let expected = crate::capture_session::protocol::prepare_capture_stimulus(&session)?;
    if manifest.stimulus != expected.layout {
        return Err("stimulus layout disagrees with the capture plan".into());
    }
    let chirp = read_wave(
        &artifact(&root, "timing-chirp.wav")?,
        manifest.plan.sample_rate_hz,
        manifest.stimulus.chirp_samples,
    )?;
    let mut routes = HashSet::new();
    let mut take_ids = HashSet::new();
    let mut raw_files = HashSet::new();
    let mut output_names = HashSet::from([
        "capture-raw.json".to_owned(),
        "capture-clock.json".to_owned(),
        "capture-handoff.json".to_owned(),
        "recordings.json".to_owned(),
        "stimulus.wav".to_owned(),
        "timing-chirp.wav".to_owned(),
    ]);
    for index in 0..manifest.takes.len() {
        for name in [
            format!("take-{index:03}.wav"),
            format!("take-{index:03}-magnitude.csv"),
            format!("take-{index:03}-phase.csv"),
            format!("take-{index:03}-ir.json"),
            format!("take-{index:03}-ir.csv"),
            format!("take-{index:03}-coherence.csv"),
        ] {
            output_names.insert(name);
        }
    }
    for take in &manifest.takes {
        if !manifest
            .plan
            .microphones
            .iter()
            .any(|mic| mic.id == take.microphone_id)
            || !manifest
                .plan
                .sources
                .iter()
                .any(|source| source.id == take.source_id)
            || take.repeat_index >= manifest.plan.repeat_count
            || take.take_id.trim().is_empty()
            || !take_ids.insert(&take.take_id)
            || !routes.insert((&take.source_id, &take.microphone_id, take.repeat_index))
            || !raw_files.insert(take.wav_file.to_ascii_lowercase())
            || !output_names.insert(take.wav_file.to_ascii_lowercase())
            || take.device_id.is_empty()
            || take.output_device_id.is_empty()
        {
            return Err("raw capture contains unknown, duplicate, or unidentified takes".into());
        }
        artifact(&root, &take.wav_file)?;
    }
    let expected_take_count = manifest
        .plan
        .microphones
        .len()
        .checked_mul(manifest.plan.sources.len())
        .and_then(|count| count.checked_mul(manifest.plan.repeat_count as usize))
        .ok_or("raw capture take count overflow")?;
    if manifest.status == RawCaptureStatus::RawComplete
        && manifest.takes.len() != expected_take_count
    {
        return Err("completed raw capture is missing source/microphone/repeat takes".into());
    }
    if manifest.status == RawCaptureStatus::RawComplete
        && ((manifest.plan.probe.is_some() && manifest.probe_pass.is_none())
            || (manifest.plan.bass_anchor.is_some() && manifest.bass_anchor_pass.is_none()))
    {
        return Err("completed raw capture is missing declared auxiliary passes".into());
    }
    let expected_loopback_count = manifest
        .plan
        .sources
        .len()
        .checked_mul(manifest.plan.repeat_count as usize)
        .ok_or("raw loopback pass count overflow")?;
    if manifest.status == RawCaptureStatus::RawComplete
        && manifest.plan.loopback.is_some()
        && manifest.loopback_files.len() != expected_loopback_count
    {
        return Err("completed raw capture is missing declared loopback passes".into());
    }
    let selected_take_ids = if options.selected_take_ids.is_empty() {
        if manifest.status == RawCaptureStatus::RawComplete && manifest.plan.repeat_count == 1 {
            Some(
                manifest
                    .takes
                    .iter()
                    .map(|take| take.take_id.clone())
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        }
    } else {
        validate_selected_take_ids(&manifest, &options.selected_take_ids)?;
        Some(options.selected_take_ids.clone())
    };
    let mut calibration_ids = HashSet::new();
    let mut calibration_bytes = Vec::new();
    for calibration in &manifest.calibrations {
        if !manifest
            .plan
            .microphones
            .iter()
            .any(|mic| mic.id == calibration.microphone_id)
            || !calibration_ids.insert(&calibration.microphone_id)
            || !output_names.insert(calibration.file.to_ascii_lowercase())
        {
            return Err("capture calibration identities are unknown or duplicated".into());
        }
        let bytes = bounded_read(&artifact(&root, &calibration.file)?, 1_048_576)?;
        if crate::capture_session::calibration_sha256(&bytes) != calibration.sha256 {
            return Err(format!(
                "calibration snapshot for {} has changed",
                calibration.microphone_id
            ));
        }
        calibration_bytes.push((&calibration.file, bytes));
    }
    if calibration_ids.len() != manifest.plan.microphones.len() {
        return Err("capture is missing microphone calibration identities".into());
    }
    let mut frozen_bench = None;
    let bench_bytes = match (
        &manifest.plan.localization_calibration_file,
        &manifest.localization_calibration,
    ) {
        (None, None) => None,
        (Some(path), Some(snapshot)) if path == Path::new(&snapshot.file) => {
            let bytes =
                crate::artifacts::read_member(&root, path, crate::artifacts::MAX_METADATA_BYTES)?;
            if crate::capture_session::calibration_sha256(&bytes) != snapshot.sha256 {
                return Err("localization calibration snapshot has changed".into());
            }
            frozen_bench =
                Some(crate::capture_session::localization::parse_bench_calibration(&bytes)?);
            if !output_names.insert(snapshot.file.to_ascii_lowercase()) {
                return Err(
                    "localization calibration filename collides with another artifact".into(),
                );
            }
            Some((&snapshot.file, bytes))
        }
        _ => {
            return Err(
                "declared localization calibration requires a frozen matching snapshot".into(),
            );
        }
    };
    let mut loopback_names = HashSet::new();
    let mut loopback_passes = HashSet::new();
    for take in &manifest.loopback_files {
        if take.repeat_index >= manifest.plan.repeat_count
            || !manifest
                .plan
                .sources
                .iter()
                .any(|source| source.id == take.source_id)
            || !loopback_passes.insert((&take.source_id, take.repeat_index))
        {
            return Err("loopback pass identities are unknown or duplicated".into());
        }
        if !loopback_names.insert(&take.wav_file)
            || !output_names.insert(take.wav_file.to_ascii_lowercase())
        {
            return Err("loopback artifact filename is duplicated or collides".into());
        }
        read_wave(
            &artifact(&root, &take.wav_file)?,
            manifest.plan.sample_rate_hz,
            take.samples,
        )?;
    }
    let transport_bytes =
        crate::capture_session::loss_evidence::read_verified(&root, &manifest.transport_evidence)?;
    for (name, _) in &transport_bytes {
        if !output_names.insert(name.to_ascii_lowercase()) {
            return Err("transport evidence artifact filename collides".into());
        }
    }
    let staged = crate::artifacts::StagedDirectory::new(output_directory)
        .map_err(|e| format!("cannot create new processed capture directory: {e}"))?;
    let output_directory = staged.path();
    std::fs::write(
        output_directory.join("capture-raw.json"),
        &raw_journal_bytes,
    )
    .map_err(|e| format!("cannot preserve raw acquisition journal: {e}"))?;
    let preserved_journal = std::fs::read(output_directory.join("capture-raw.json"))
        .map_err(|error| format!("cannot verify preserved raw acquisition journal: {error}"))?;
    if preserved_journal != raw_journal_bytes {
        return Err("preserved raw acquisition journal bytes changed during copy".into());
    }
    for (name, bytes) in transport_bytes {
        std::fs::write(output_directory.join(name), bytes)
            .map_err(|e| format!("cannot preserve transport evidence: {e}"))?;
    }
    for (file, bytes) in calibration_bytes {
        std::fs::write(output_directory.join(file), bytes).map_err(|e| e.to_string())?;
    }
    if let Some((file, bytes)) = bench_bytes {
        std::fs::write(output_directory.join(file), bytes).map_err(|e| e.to_string())?;
    }
    for take in &manifest.loopback_files {
        let bytes = crate::artifacts::read_member(
            &root,
            Path::new(&take.wav_file),
            crate::artifacts::MAX_AUDIO_BYTES,
        )?;
        std::fs::write(output_directory.join(&take.wav_file), bytes).map_err(|e| e.to_string())?;
    }
    for name in ["timing-chirp.wav", "stimulus.wav"] {
        std::fs::copy(artifact(&root, name)?, output_directory.join(name))
            .map_err(|e| e.to_string())?;
    }
    for wav in [
        manifest
            .probe_pass
            .as_ref()
            .map(|pass| pass.wav_file.as_str()),
        manifest
            .bass_anchor_pass
            .as_ref()
            .map(|pass| pass.wav_file.as_str()),
    ]
    .into_iter()
    .flatten()
    {
        std::fs::copy(artifact(&root, wav)?, output_directory.join(wav))
            .map_err(|e| e.to_string())?;
    }
    let mut result = ClockProcessedManifest {
        localization_calibration: manifest.localization_calibration.clone(),
        version: 1,
        plan: manifest.plan.clone(),
        raw_status: Some(manifest.status),
        selected_take_ids,
        ir_microphone,
        timing_reference_output_channel: manifest.timing_reference_output_channel,
        probe_pass: manifest.probe_pass.clone(),
        bass_anchor_pass: manifest.bass_anchor_pass.clone(),
        loopback_files: manifest.loopback_files.clone(),
        ctc_measurements: None,
        ctc_files: Vec::new(),
        parent_inventory_file: Some("capture-raw.json".into()),
        stimulus: manifest.stimulus.clone(),
        calibrations: manifest.calibrations.clone(),
        takes: Vec::new(),
        recording_manifest: None,
        reflection_reports: Vec::new(),
        localization_report: None,
        pending_processing: vec![
            "calibrated_analysis".into(),
            "take_quality".into(),
            "reflection_directions".into(),
            "localization".into(),
        ],
    };
    // Parse each microphone's calibration file once per session and intersect
    // their frequency spans so minor endpoint differences (e.g. 19.95 vs 20.0 Hz)
    // never break GD-Opt exact response-grid equality across takes.
    let mut session_low_hz = manifest.plan.sweep.start_hz;
    let mut session_high_hz = manifest.plan.sweep.end_hz;
    let mut cached_compensations: std::collections::HashMap<
        &str,
        math_audio_dsp::analysis::MicrophoneCompensation,
    > = std::collections::HashMap::with_capacity(manifest.calibrations.len());
    for calibration in &manifest.calibrations {
        if let Ok(comp) = math_audio_dsp::analysis::MicrophoneCompensation::from_file(
            &output_directory.join(&calibration.file),
        ) {
            if let Some(&first) = comp.frequencies.first() {
                session_low_hz = session_low_hz.max(f64::from(first));
            }
            if let Some(&last) = comp.frequencies.last() {
                session_high_hz = session_high_hz.min(f64::from(last));
            }
            cached_compensations.insert(calibration.microphone_id.as_str(), comp);
        }
    }
    let session_band_hz =
        (session_low_hz < session_high_hz).then_some((session_low_hz, session_high_hz));

    let mut take_fits = Vec::new();
    for (index, take) in manifest.takes.iter().enumerate() {
        // Analyze the retained original-clock snapshot so the imported evidence
        // is bound to these exact samples after the raw directory is moved.
        let raw_name = take.wav_file.clone();
        std::fs::copy(
            artifact(&root, &take.wav_file)?,
            output_directory.join(&raw_name),
        )
        .map_err(|error| error.to_string())?;
        let samples = read_wave(
            &output_directory.join(&raw_name),
            manifest.plan.sample_rate_hz,
            take.samples,
        )?;
        let (clock_provenance, clock_fit) =
            super::fit_capture_clock(&manifest, take, &samples, &chirp);
        take_fits.push(clock_fit);
        let corrected = super::apply_clock_fit(
            clock_provenance,
            clock_fit,
            &samples,
            manifest.stimulus.total_samples,
        );
        let calibration = manifest
            .calibrations
            .iter()
            .find(|calibration| calibration.microphone_id == take.microphone_id)
            .ok_or("missing microphone calibration")?;
        let cached_comp = cached_compensations.get(calibration.microphone_id.as_str());
        let mut analysis = crate::capture_session::analysis::analyze_capture(
            &samples,
            corrected.samples.as_deref(),
            &expected,
            &manifest.plan,
            &output_directory.join(&calibration.file),
            cached_comp,
            output_directory,
            index,
        );
        // Export common-reference phase/IR whenever the clock fit is coherent,
        // the capture did not clip, and at least one octave band has valid SNR.
        // Do not block phase export merely because a speaker rolls off below
        // 30 dB SNR in an out-of-passband octave (e.g. subwoofers >200 Hz or
        // bookshelves <40 Hz); downstream `RoomEQ` enforces its own per-band
        // quality gate.
        let has_usable_band_snr = analysis
            .frequency_snr
            .iter()
            .any(|band| band.snr_db.is_some_and(f64::is_finite));
        if corrected.provenance.basis == super::CaptureClockBasis::FixedAcousticReference
            && corrected.provenance.magnitude_only_reason.is_none()
            && analysis.clipped_samples == 0
            && analysis.magnitude_file.is_some()
            && has_usable_band_snr
            && let (Some(samples), Some(residual_us)) = (
                corrected.samples.as_deref(),
                corrected.provenance.residual_uncertainty_us,
            )
        {
            match crate::capture_session::phase::write_phase_with_bounds(
                samples,
                &expected,
                &manifest.plan,
                &output_directory.join(&calibration.file),
                cached_comp,
                output_directory,
                index,
                residual_us,
                session_band_hz,
            ) {
                Ok(artifacts) => analysis.common_reference = Some(artifacts),
                Err(error) => analysis
                    .issues
                    .push(format!("common-reference phase unavailable: {error}")),
            }
        }
        let audio_file = format!("take-{index:03}.wav");
        crate::signal_recorder::write_wav_file(
            &output_directory.join(&audio_file),
            corrected.samples.as_deref().unwrap_or(&samples),
            manifest.plan.sample_rate_hz,
            1,
        )?;
        result.takes.push(ClockProcessedTake {
            raw: take.clone(),
            audio_file,
            clock: corrected.provenance,
            analysis: Some(analysis),
        });
    }
    if let Some(warning) = joint_response_grid_warning(output_directory, &result.takes) {
        result
            .pending_processing
            .push(format!("joint_optimization: {warning}"));
    }
    result.reflection_reports =
        crate::capture_session::reflections::analyze_sources(&result, output_directory);
    result
        .pending_processing
        .retain(|stage| stage != "reflection_directions");
    result.localization_report = Some(
        crate::capture_session::localization::localize_session_with_bench(
            &result,
            output_directory,
            output_directory,
            &take_fits,
            frozen_bench,
        ),
    );
    result
        .pending_processing
        .retain(|stage| stage != "localization");
    if result.takes.iter().all(|take| {
        take.analysis.as_ref().is_some_and(|analysis| {
            analysis.common_reference.is_some() && analysis.issues.is_empty()
        })
    }) {
        result
            .pending_processing
            .retain(|stage| stage != "take_quality");
    }
    if result.takes.iter().all(|take| {
        take.analysis
            .as_ref()
            .is_some_and(|analysis| analysis.magnitude_file.is_some())
    }) {
        result
            .pending_processing
            .retain(|stage| stage != "calibrated_analysis");
    }
    match crate::capture_session::manifest::recording_configuration(&result) {
        Ok(configuration) => {
            let name = crate::recording_helpers::RECORDINGS_FILENAME;
            let json = serde_json::to_vec_pretty(&configuration).map_err(|e| e.to_string())?;
            save_recording_session_json(&output_directory.join(name), &json)
                .map_err(|e| e.to_string())?;
            result.recording_manifest = Some(name.into());
        }
        Err(reason) => result
            .pending_processing
            .push(format!("recording_manifest: {reason}")),
    }
    if let Some(ctc) =
        super::super::ctc::assemble_ctc_takes(&result, output_directory, output_directory)?
    {
        result.ctc_measurements = Some(ctc.fragment_file);
        result.ctc_files = ctc.files;
    }
    let json = serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?;
    save_recording_session_json(&output_directory.join("capture-clock.json"), &json)
        .map_err(|e| e.to_string())?;
    if result.recording_manifest.is_some() {
        crate::capture_session::handoff::publish_capture_handoff(
            &result,
            manifest.status,
            &raw_journal_bytes,
            output_directory,
        )?;
    }
    staged.publish()?;
    Ok(result)
}

/// Frequency grid of a written response CSV, if the file parses.
///
/// Reads only the first column (`frequency_hz`), skipping the header
/// row. Returns `None` for missing, unreadable, header-only, or
/// non-finite grids; the joint-grid check skips such takes instead of
/// failing the run, since the take's own analysis issues already
/// explain why it is unusable.
pub(super) fn response_grid_csv(path: &Path) -> Option<Vec<f64>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut grid = Vec::new();
    for line in text.lines().skip(1) {
        let cell = line.split(',').next()?.trim();
        if cell.is_empty() {
            continue;
        }
        let frequency: f64 = cell.parse().ok()?;
        if !frequency.is_finite() {
            return None;
        }
        grid.push(frequency);
    }
    (!grid.is_empty()).then_some(grid)
}

/// First grid mismatch across take response grids, if any.
///
/// Compares every grid against the first exactly, bin for bin: joint
/// GD-Opt optimization requires identical grids and skips otherwise.
/// Returns `None` for fewer than two grids or a fully matching set.
#[expect(
    clippy::float_cmp,
    reason = "Frequency-grid metadata must match exactly; an approximate match would hide a different analysis grid."
)]
pub(super) fn first_grid_mismatch(grids: &[(&str, Vec<f64>)]) -> Option<String> {
    let (first_id, first_grid) = grids.first()?;
    for (take_id, grid) in &grids[1..] {
        if grid.len() != first_grid.len() {
            return Some(format!(
                "response grids differ across takes ({first_id} vs {take_id}: {} vs {} bins)",
                first_grid.len(),
                grid.len()
            ));
        }
        if *grid != *first_grid {
            let bin = grid
                .iter()
                .zip(first_grid.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Some(format!(
                "response grids differ across takes ({first_id} vs {take_id}: first difference at bin {bin})"
            ));
        }
    }
    None
}

/// Joint-optimization grid warning for one process run, if any.
///
/// Collects the phase-response grids of every analyzed take and
/// requires exact equality: subs and mains for joint optimization
/// must come from one plan/process run with identical grids, and
/// `RoomEQ` GD-Opt skips joint optimization otherwise. Takes without a
/// readable phase response are skipped, since their own analysis
/// issues already cover them; fewer than two comparable takes needs
/// no warning.
fn joint_response_grid_warning(
    output_directory: &Path,
    takes: &[ClockProcessedTake],
) -> Option<String> {
    let mut grids = Vec::new();
    for take in takes {
        let Some(analysis) = take.analysis.as_ref() else {
            continue;
        };
        let Some(common) = analysis.common_reference.as_ref() else {
            continue;
        };
        let Some(grid) = response_grid_csv(&output_directory.join(&common.response_file)) else {
            continue;
        };
        grids.push((take.raw.take_id.as_str(), grid));
    }
    first_grid_mismatch(&grids).map(|mismatch| {
        format!(
            "{mismatch}; subs+mains for joint optimization must come from one plan/process run with identical grids, GD-Opt will skip"
        )
    })
}

fn normalize_legacy_take_ids(manifest: &mut RawCaptureManifest) -> Result<(), String> {
    let missing = manifest
        .takes
        .iter()
        .filter(|take| take.take_id.trim().is_empty())
        .count();
    if missing == 0 {
        return Ok(());
    }
    if missing != manifest.takes.len() || manifest.plan.repeat_count != 1 {
        return Err("raw capture mixes missing take IDs or omits repeated-take identities".into());
    }
    for take in &mut manifest.takes {
        take.take_id = crate::capture_session::record::stable_take_id(
            &take.source_id,
            &take.microphone_id,
            take.repeat_index,
        );
    }
    Ok(())
}

fn validate_selected_take_ids(
    manifest: &RawCaptureManifest,
    selected_take_ids: &[String],
) -> Result<(), String> {
    let mut selected = HashSet::new();
    let mut pairs = HashSet::new();
    for id in selected_take_ids {
        if !selected.insert(id.as_str()) {
            return Err(format!("selected take ID is duplicated: {id}"));
        }
        let take = manifest
            .takes
            .iter()
            .find(|take| take.take_id == *id)
            .ok_or_else(|| format!("selected take ID is unknown: {id}"))?;
        if !pairs.insert((take.source_id.as_str(), take.microphone_id.as_str())) {
            return Err(format!(
                "selection contains more than one take for {}/{}",
                take.source_id, take.microphone_id
            ));
        }
    }
    let expected = manifest
        .plan
        .sources
        .len()
        .checked_mul(manifest.plan.microphones.len())
        .ok_or("selected take count overflow")?;
    if selected_take_ids.len() != expected {
        return Err(
            "selection must contain exactly one completed take per source/microphone pair".into(),
        );
    }
    Ok(())
}
