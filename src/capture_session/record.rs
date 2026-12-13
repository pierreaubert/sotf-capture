//! Worker-thread acquisition and durable raw artifacts for multi-microphone sessions.
//!
//! Raw acquisition is intentionally not an import-ready corrected measurement.
//! The journal records pending clock/calibration processing rather than inventing
//! timing certainty. Completed sources survive a later device failure or cancel.

// The acquisition runners below are hardware-path orchestration also
// covered by unit tests, so their imports live under the same condition.
// The plan/stimulus types stay unconditional: the durable manifest keeps
// them in DSP-only builds.
use super::CaptureSessionPlan;
#[cfg(any(test, feature = "capture-io"))]
use super::ValidatedCaptureSession;
use super::protocol::CaptureStimulusLayout;
#[cfg(any(test, feature = "capture-io"))]
use super::protocol::prepare_capture_stimulus;
#[cfg(any(test, feature = "capture-io"))]
use crate::recording_helpers::save_recording_session_json;
#[cfg(test)]
use crate::signal_recorder::MultiCaptureResult;
#[cfg(feature = "capture-io")]
use crate::signal_recorder::multi_capture::capture_multidevice_to_files;
#[cfg(any(test, feature = "capture-io"))]
use crate::signal_recorder::{CancelFlag, write_wav_file};
#[cfg(any(test, feature = "capture-io"))]
use crate::signal_recorder::{CaptureInput, CaptureOutputSegment, MultiCaptureRequest};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
#[cfg(any(test, feature = "capture-io"))]
use std::io::Read as _;
#[cfg(any(test, feature = "capture-io"))]
use std::path::Path;
#[cfg(any(test, feature = "capture-io"))]
use std::sync::atomic::Ordering;

#[cfg(any(test, feature = "capture-io"))]
mod storage;
#[cfg(any(test, feature = "capture-io"))]
use storage::SessionResult;

mod checkpoint;
pub(crate) use checkpoint::validate as validate_acquisition_checkpoint;
pub use checkpoint::{CaptureCheckpoint, CapturePassIdentity, CapturePhase};

/// Raw acquisition state; completion does not imply coherent measurement validity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawCaptureStatus {
    /// One or more declared sweep or auxiliary passes remain to be committed.
    Capturing,
    /// All raw takes exist; timing and calibrated analysis remain pending.
    RawComplete,
    /// User cancellation stopped acquisition.
    Cancelled,
    /// Acquisition or artifact writing failed.
    Failed,
}

/// An immutable calibration snapshot associated with one physical microphone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureCalibration {
    /// Microphone identity from the session declaration.
    pub microphone_id: String,
    /// Snapshot file relative to the capture directory.
    pub file: String,
    /// SHA-256 of the exact snapshot bytes.
    pub sha256: String,
}

/// Exact supporting input bytes frozen before acquisition begins.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureFileSnapshot {
    /// Single filename within the capture directory.
    pub file: String,
    /// SHA-256 of the captured file bytes.
    pub sha256: String,
}

/// One source/microphone pair captured on its original device clock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawCaptureTake {
    /// Stable identity within the immutable raw journal.
    #[serde(default)]
    pub take_id: String,
    /// Zero-based acquisition repeat declared by the session plan.
    #[serde(default)]
    pub repeat_index: u32,
    /// Actual device ID returned by the audio backend.
    pub device_id: String,
    /// Actual output device ID returned by the audio backend.
    pub output_device_id: String,
    /// Source label from the session declaration.
    pub source_id: String,
    /// Microphone label from the session declaration.
    pub microphone_id: String,
    /// Raw float WAV relative to the session directory.
    pub wav_file: String,
    /// Number of raw device-clock samples, including pre/post-roll.
    pub samples: usize,
    /// Negotiated input PCM format before float conversion.
    pub input_sample_format: String,
    /// Negotiated playback PCM format.
    pub output_sample_format: String,
    /// Peak absolute raw amplitude; values at or above 1 require clipping review.
    pub peak_amplitude: f32,
    /// Number of raw samples at or above full scale.
    pub clipped_samples: usize,
}

/// Completed delay-probe pass journaled with the sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureProbePass {
    /// Mono probe WAV relative to the session directory.
    pub wav_file: String,
    /// Recording microphone identity (always the first plan microphone).
    pub microphone_id: String,
    /// Per-channel arrivals and alignment delays.
    pub results: crate::signal_recorder::ProbeDelayResults,
}

/// Completed bass-anchor pass journaled with the sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureBassAnchorPass {
    /// Anchor WAV relative to the session directory (mic + loopback
    /// stereo when a loopback channel was recorded, else mono).
    pub wav_file: String,
    /// Recording microphone identity (always the first plan microphone).
    pub microphone_id: String,
    /// Loopback input channel on the microphone's device, when recorded.
    pub loopback_channel: Option<u16>,
    /// Per-channel low-frequency phase evidence.
    pub results: crate::signal_recorder::BassAnchorResults,
}

/// One recorded loopback take, backing CTC raw-sweep alignment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureLoopbackTake {
    /// Zero-based repeat index within the session.
    pub repeat_index: u32,
    /// Source identity playing during the take.
    pub source_id: String,
    /// Mono loopback WAV relative to the session directory.
    pub wav_file: String,
    /// Recorded sample count.
    pub samples: usize,
    /// Negotiated input device identity.
    pub device_id: String,
    /// Negotiated input sample format.
    pub input_sample_format: String,
    /// Peak absolute amplitude in linear units.
    pub peak_amplitude: f32,
    /// Samples at or above digital full scale.
    pub clipped_samples: usize,
}

/// Durable acquisition journal, separate from corrected recording imports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawCaptureManifest {
    /// Durable active phase and committed-result bitmap; absent in legacy journals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CaptureCheckpoint>,
    /// Exact failed-acquisition reports retained with this journal and its handoff.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transport_evidence: Vec<CaptureFileSnapshot>,
    /// Frozen bench calibration; absent when no bench correction was declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localization_calibration: Option<CaptureFileSnapshot>,
    /// Raw artifact schema version.
    pub version: u32,
    /// Frozen user declaration, including geometry, gains, and orientations.
    pub plan: CaptureSessionPlan,
    /// Loopback takes, one per repeat/source when the plan declares CTC.
    #[serde(default)]
    pub loopback_files: Vec<CaptureLoopbackTake>,
    /// Completed probe pass; absent when the plan declares none.
    #[serde(default)]
    pub probe_pass: Option<CaptureProbePass>,
    /// Completed anchor pass; absent when the plan declares none.
    #[serde(default)]
    pub bass_anchor_pass: Option<CaptureBassAnchorPass>,
    /// Explicit timing-chirp and sweep positions on the stimulus clock.
    pub stimulus: CaptureStimulusLayout,
    /// Fixed chirp output route; absent in older journals that used each source.
    #[serde(default)]
    pub timing_reference_output_channel: Option<u16>,
    /// Raw acquisition lifecycle state.
    pub status: RawCaptureStatus,
    /// Processing still required before measurement import/coherent consumers.
    pub pending_processing: Vec<String>,
    /// Calibration snapshots made before opening devices.
    pub calibrations: Vec<CaptureCalibration>,
    /// Complete raw source/microphone recordings saved so far.
    pub takes: Vec<RawCaptureTake>,
    /// Failure or cancellation reason, when acquisition did not complete.
    pub error: Option<String>,
}

/// Progress notification emitted on the caller's worker thread.
#[derive(Debug, Clone)]
pub struct CaptureProgress {
    /// Zero-based index of the source about to be captured.
    pub source_index: usize,
    /// Total number of sequential sources.
    pub source_count: usize,
    /// Source label for frontend display.
    pub source_id: String,
    /// Zero-based independent repeat currently being recorded.
    pub repeat_index: u32,
    /// Total repeats declared by the session plan.
    pub repeat_count: u32,
}

pub(crate) fn stable_take_id(source_id: &str, microphone_id: &str, repeat_index: u32) -> String {
    let mut identity = Sha256::new();
    identity.update(repeat_index.to_be_bytes());
    for label in [source_id, microphone_id] {
        identity.update((label.len() as u64).to_be_bytes());
        identity.update(label.as_bytes());
    }
    format!(
        "take-r{repeat_index:03}-{}",
        super::digest_lower_hex(identity.finalize().as_ref())
    )
}

#[cfg(any(test, feature = "capture-io"))]
fn save_manifest(directory: &Path, manifest: &mut RawCaptureManifest) -> Result<(), String> {
    checkpoint::refresh(manifest);
    super::loss_evidence::refresh(directory, &mut manifest.transport_evidence)?;
    let json = serde_json::to_vec_pretty(manifest)
        .map_err(|e| format!("cannot serialize capture journal: {e}"))?;
    save_recording_session_json(&directory.join("capture-raw.json"), &json)
        .map_err(|e| format!("cannot save capture journal: {e}"))
}

/// Record all declared sources with simultaneous microphone input streams.
///
/// Resolve calibration paths against `plan_directory`. `output_directory` must
/// not already exist; existing recordings are never overwritten. Run on a worker
/// thread. Cancellation retains complete sources with an explicit cancelled state.
///
/// Probe every plan microphone awake before the take loop.
///
/// One wake request exercises all input streams plus the output stream on the
/// first source channel; every mic must lag-lock the burst before the session
/// proceeds. Retries inside `budget`, then proceeds anyway: a sleeping chain
/// usually answers within one or two bursts, while a truly dead chain fails
/// fast on the first real take with the backend error. Returns `Err` only on
/// cancellation.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The positive fixed wake tail is rounded up to a whole number of audio frames."
)]
#[cfg(any(test, feature = "capture-io"))]
fn wake_session_chain<R: SessionResult>(
    capture: &mut impl FnMut(MultiCaptureRequest, &CancelFlag) -> Result<R, String>,
    session: &ValidatedCaptureSession,
    cancel: &CancelFlag,
    budget: std::time::Duration,
) -> Result<(), String> {
    use crate::signal_recorder::wake::{WAKE_ERROR_BACKOFF_MS, WAKE_TAIL_SECS, wake_burst_samples};
    use std::thread::sleep;
    use std::time::Instant;

    let rate = session.plan().sample_rate_hz;
    let burst = wake_burst_samples(rate, session.plan().sweep.amplitude as f32);
    if session.plan().sources.is_empty() {
        return Ok(());
    }
    let wake_output_channel = super::timing_emitter_channel(session);
    let inputs: Vec<CaptureInput> = session
        .plan()
        .microphones
        .iter()
        .map(|mic| CaptureInput {
            device: mic.device.clone(),
            channel: mic.input_channel,
        })
        .collect();
    if burst.is_empty() || inputs.is_empty() {
        return Ok(());
    }
    let mut stimulus = burst.clone();
    stimulus.extend(std::iter::repeat_n(
        0.0,
        (WAKE_TAIL_SECS * f64::from(rate)).ceil() as usize,
    ));
    let minimum =
        math_audio_dsp::analysis::MeasurementQualityConfig::default().minimum_lag_confidence;
    let deadline = Instant::now() + budget;
    let mut attempts = 0_u32;
    while Instant::now() < deadline {
        attempts += 1;
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let response = capture(
            MultiCaptureRequest {
                inputs: inputs.clone(),
                output_device: session.plan().output_device.clone(),
                output_channel: wake_output_channel,
                output_stream_width: plan_output_stream_width(session),
                output_overrides: Vec::new(),
                sample_rate_hz: rate,
                stimulus: stimulus.clone(),
            },
            cancel,
        );
        match response.and_then(SessionResult::into_session) {
            Ok(captured) if captured.recordings.len() == inputs.len() => {
                let awake = captured.recordings.iter().all(|recording| {
                    recording
                        .wake_samples(rate as usize * 10)
                        .is_ok_and(|samples| {
                            math_audio_dsp::analysis::estimate_lag_with_confidence(&burst, &samples)
                                .is_ok_and(|lag| lag.confidence >= minimum)
                        })
                });
                if awake {
                    if attempts > 1 {
                        log::info!("Audio chain awake after {attempts} wake-up attempts");
                    } else {
                        log::debug!("Audio chain awake on first wake-up attempt");
                    }
                    return Ok(());
                }
            }
            Err(_) => sleep(std::time::Duration::from_millis(WAKE_ERROR_BACKOFF_MS)),
            Ok(_) => {}
        }
    }
    log::warn!(
        "Audio chain did not respond within {:.0}s of wake-up probes — proceeding; the first take will fail fast on a dead chain",
        budget.as_secs_f64(),
    );
    Ok(())
}

/// Record all declared sources with simultaneous microphone input streams.
///
/// Resolve calibration paths against `plan_directory`. `output_directory` must
/// not already exist; existing recordings are never overwritten. Run on a worker
/// thread. Cancellation retains complete sources with an explicit cancelled state.
///
/// # Errors
/// Returns configuration, calibration, device, cancellation, or filesystem errors.
/// An error after acquisition starts preserves its journal and completed sources.
#[cfg(feature = "capture-io")]
pub fn record_capture_session(
    session: &ValidatedCaptureSession,
    plan_directory: &Path,
    output_directory: &Path,
    cancel: &CancelFlag,
    progress: impl FnMut(CaptureProgress),
) -> Result<RawCaptureManifest, String> {
    let manifest = record_with(
        session,
        plan_directory,
        output_directory,
        cancel,
        progress,
        |request, cancel| capture_multidevice_to_files(request, output_directory, cancel),
    )?;
    run_auxiliary_passes(
        session,
        output_directory,
        cancel,
        manifest,
        crate::signal_recorder::probe_channel_delays_with_recording,
        crate::signal_recorder::run_bass_anchor_with_recording,
    )
}

/// Probe WAV name inside raw and processed session directories.
#[cfg(any(test, feature = "capture-io"))]
const PROBE_WAV_FILE: &str = "probe.wav";
/// Bass-anchor WAV name inside raw and processed session directories.
#[cfg(any(test, feature = "capture-io"))]
const BASS_ANCHOR_WAV_FILE: &str = "bass-anchor.wav";

/// Stream width the plan's output indices are interpreted against:
/// one past the highest declared output channel (sources plus the
/// timing-reference emitter). Declared on every request so backends
/// never truncate the stream to a single take's highest index,
/// which would let ALSA/PipeWire reassign positions (sotf#258).
fn plan_output_stream_width(session: &ValidatedCaptureSession) -> Option<u16> {
    let plan = session.plan();
    let highest = plan
        .sources
        .iter()
        .map(|source| source.output_channel)
        .chain([super::timing_emitter_channel(session)])
        .chain(plan.loopback.as_ref().and_then(|lb| lb.output_channel))
        .max()?;
    Some(highest.saturating_add(1))
}

/// Run declared probe/anchor passes after the sweeps and journal them.
///
/// Channels follow the plan sources in order; the first microphone records.
/// A declared pass that fails marks the session Failed with its reason while
/// preserving completed sweeps for explicit-selection processing. Runners are
/// injected so hardware-free tests can supply canned results.
#[cfg(any(test, feature = "capture-io"))]
#[expect(
    clippy::too_many_lines,
    reason = "Journal every auxiliary phase and terminal outcome in one control flow."
)]
pub(crate) fn run_auxiliary_passes(
    session: &ValidatedCaptureSession,
    output_directory: &Path,
    cancel: &CancelFlag,
    mut manifest: RawCaptureManifest,
    mut probe_runner: impl FnMut(
        &[u16],
        Option<u16>,
        &[String],
        u32,
        f32,
        f32,
        Option<&str>,
        Option<&str>,
        u16,
        &Path,
        f32,
        Option<CancelFlag>,
    ) -> Result<crate::signal_recorder::ProbeDelayResults, String>,
    mut anchor_runner: impl FnMut(
        &[u16],
        Option<u16>,
        &[String],
        u32,
        f32,
        f32,
        f32,
        u16,
        f32,
        Option<&str>,
        Option<&str>,
        u16,
        Option<u16>,
        &Path,
        f32,
        Option<CancelFlag>,
    ) -> Result<crate::signal_recorder::BassAnchorResults, String>,
) -> Result<RawCaptureManifest, String> {
    let plan = session.plan();
    if plan.probe.is_none() && plan.bass_anchor.is_none() {
        return Ok(manifest);
    }
    manifest.status = RawCaptureStatus::Capturing;
    checkpoint::set_phase(&mut manifest, CapturePhase::AwaitingAuxiliary);
    save_manifest(output_directory, &mut manifest)?;
    let fail = |manifest: &mut RawCaptureManifest, error: String| -> String {
        manifest.status = if error == "cancelled" || error.starts_with("cancelled; ") {
            RawCaptureStatus::Cancelled
        } else {
            RawCaptureStatus::Failed
        };
        manifest.error = Some(error.clone());
        save_manifest(output_directory, manifest).map_or_else(
            |save_error| format!("{error}; additionally {save_error}"),
            |()| error.clone(),
        )
    };
    let channels: Vec<u16> = plan
        .sources
        .iter()
        .map(|source| source.output_channel)
        .collect();
    let names: Vec<String> = plan
        .sources
        .iter()
        .map(|source| source.id.clone())
        .collect();
    let microphone = &plan.microphones[0];
    if cancel.load(Ordering::Relaxed) {
        let error = fail(&mut manifest, "cancelled".into());
        return Err(error);
    }
    if let Some(probe) = &plan.probe {
        checkpoint::set_phase(&mut manifest, CapturePhase::Probe);
        save_manifest(output_directory, &mut manifest)?;
        let wav = output_directory.join(PROBE_WAV_FILE);
        match probe_runner(
            &channels,
            plan_output_stream_width(session),
            &names,
            plan.sample_rate_hz,
            probe.probe_duration_ms,
            probe.silence_duration_ms,
            Some(plan.output_device.as_str()),
            Some(microphone.device.as_str()),
            microphone.input_channel,
            &wav,
            probe.signal_level_db,
            Some(CancelFlag::clone(cancel)),
        ) {
            Ok(results) => {
                manifest.probe_pass = Some(CaptureProbePass {
                    wav_file: PROBE_WAV_FILE.into(),
                    microphone_id: microphone.id.clone(),
                    results,
                });
                save_manifest(output_directory, &mut manifest)?;
            }
            Err(error) => return Err(fail(&mut manifest, error)),
        }
    }
    if cancel.load(Ordering::Relaxed) {
        let error = fail(&mut manifest, "cancelled".into());
        return Err(error);
    }
    if let Some(anchor) = &plan.bass_anchor {
        checkpoint::set_phase(&mut manifest, CapturePhase::BassAnchor);
        save_manifest(output_directory, &mut manifest)?;
        let loopback_channel = plan.loopback.as_ref().map(|route| route.input_channel);
        let wav = output_directory.join(BASS_ANCHOR_WAV_FILE);
        match anchor_runner(
            &channels,
            plan_output_stream_width(session),
            &names,
            plan.sample_rate_hz,
            anchor.bass_freq_hz,
            anchor.bass_duration_s,
            anchor.fade_ms,
            anchor.num_windows,
            anchor.silence_duration_ms,
            Some(plan.output_device.as_str()),
            Some(microphone.device.as_str()),
            microphone.input_channel,
            loopback_channel,
            &wav,
            anchor.signal_level_db,
            Some(CancelFlag::clone(cancel)),
        ) {
            Ok(results) => {
                manifest.bass_anchor_pass = Some(CaptureBassAnchorPass {
                    wav_file: BASS_ANCHOR_WAV_FILE.into(),
                    microphone_id: microphone.id.clone(),
                    loopback_channel,
                    results,
                });
                save_manifest(output_directory, &mut manifest)?;
            }
            Err(error) => return Err(fail(&mut manifest, error)),
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(fail(&mut manifest, "cancelled".into()));
    }
    manifest.status = RawCaptureStatus::RawComplete;
    checkpoint::set_phase(&mut manifest, CapturePhase::Complete);
    save_manifest(output_directory, &mut manifest)?;
    Ok(manifest)
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep the ordered acquisition and artifact-processing phases together so cleanup and provenance remain explicit."
)]
#[cfg(any(test, feature = "capture-io"))]
fn record_with<R: SessionResult>(
    session: &ValidatedCaptureSession,
    plan_directory: &Path,
    output_directory: &Path,
    cancel: &CancelFlag,
    mut progress: impl FnMut(CaptureProgress),
    mut capture: impl FnMut(MultiCaptureRequest, &CancelFlag) -> Result<R, String>,
) -> Result<RawCaptureManifest, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let stimulus = prepare_capture_stimulus(session)?;
    // Parse copies of the exact bytes we hash/save, not a second read of mutable
    // user calibration files. Every calibration must load before audio starts.
    let snapshots =
        tempfile::tempdir().map_err(|e| format!("cannot stage calibration files: {e}"))?;
    let mut calibrations = Vec::new();
    let localization_calibration = session
        .plan()
        .localization_calibration_file
        .as_ref()
        .map(|path| -> Result<CaptureFileSnapshot, String> {
            let bytes = crate::artifacts::read_file(
                &plan_directory.join(path),
                crate::artifacts::MAX_METADATA_BYTES,
            )?;
            super::localization::parse_bench_calibration(&bytes)?;
            let file = "localization-calibration.json".to_string();
            std::fs::write(snapshots.path().join(&file), &bytes).map_err(|e| e.to_string())?;
            Ok(CaptureFileSnapshot {
                file,
                sha256: super::calibration_sha256(&bytes),
            })
        })
        .transpose()?;
    for (index, mic) in session.plan().microphones.iter().enumerate() {
        let path = plan_directory.join(&mic.calibration_file);
        // Calibration is a small text curve. Bound external file reads to 1 MiB.
        let file = std::fs::File::open(&path)
            .map_err(|e| format!("cannot read calibration for {}: {e}", mic.id))?;
        let mut bytes = Vec::new();
        file.take(1_048_577)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read calibration for {}: {e}", mic.id))?;
        if bytes.len() > 1_048_576 {
            return Err(format!("calibration for {} exceeds 1 MiB", mic.id));
        }
        let extension = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if !extension.eq_ignore_ascii_case("txt") && !extension.eq_ignore_ascii_case("csv") {
            return Err(format!(
                "calibration for {} must be a .txt or .csv curve",
                mic.id
            ));
        }
        let file = format!("calibration-{index:02}.{}", extension.to_ascii_lowercase());
        let snapshot = snapshots.path().join(&file);
        std::fs::write(&snapshot, &bytes).map_err(|e| e.to_string())?;
        math_audio_dsp::analysis::MicrophoneCompensation::from_file(&snapshot)
            .map_err(|e| format!("invalid calibration for {}: {e}", mic.id))?;
        calibrations.push(CaptureCalibration {
            microphone_id: mic.id.clone(),
            file,
            sha256: super::calibration_sha256(&bytes),
        });
    }
    std::fs::create_dir(output_directory)
        .map_err(|e| format!("cannot create new capture directory: {e}"))?;
    let mut manifest = RawCaptureManifest {
        checkpoint: None,
        transport_evidence: Vec::new(),
        localization_calibration,
        version: 1,
        plan: session.plan().clone(),
        stimulus: stimulus.layout,
        timing_reference_output_channel: Some(super::timing_emitter_channel(session)),
        status: RawCaptureStatus::Capturing,
        pending_processing: vec![
            "clock_correction".into(),
            "calibrated_analysis".into(),
            "take_quality".into(),
        ],
        calibrations,
        takes: Vec::new(),
        loopback_files: Vec::new(),
        error: None,
        probe_pass: None,
        bass_anchor_pass: None,
    };
    if let Some(snapshot) = &manifest.localization_calibration {
        manifest.plan.localization_calibration_file = Some(snapshot.file.clone().into());
    }
    checkpoint::set_phase(&mut manifest, CapturePhase::Preparing);
    save_manifest(output_directory, &mut manifest)?;
    let result = (|| -> Result<(), String> {
        if let Some(snapshot) = &manifest.localization_calibration {
            std::fs::copy(
                snapshots.path().join(&snapshot.file),
                output_directory.join(&snapshot.file),
            )
            .map_err(|e| e.to_string())?;
        }
        for calibration in &manifest.calibrations {
            std::fs::copy(
                snapshots.path().join(&calibration.file),
                output_directory.join(&calibration.file),
            )
            .map_err(|e| format!("cannot save calibration snapshot: {e}"))?;
        }
        write_wav_file(
            &output_directory.join("stimulus.wav"),
            &stimulus.samples,
            session.plan().sample_rate_hz,
            1,
        )?;
        write_wav_file(
            &output_directory.join("timing-chirp.wav"),
            &stimulus.timing_chirp,
            session.plan().sample_rate_hz,
            1,
        )?;
        checkpoint::set_phase(&mut manifest, CapturePhase::Waking);
        save_manifest(output_directory, &mut manifest)?;
        wake_session_chain(
            &mut capture,
            session,
            cancel,
            std::time::Duration::from_secs_f64(crate::signal_recorder::wake::WAKE_BUDGET_SECS),
        )?;
        for repeat_index in 0..session.plan().repeat_count {
            for (source_index, source) in session.plan().sources.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                checkpoint::set_phase(
                    &mut manifest,
                    CapturePhase::Sweep {
                        source_id: source.id.clone(),
                        repeat_index,
                    },
                );
                save_manifest(output_directory, &mut manifest)?;
                progress(CaptureProgress {
                    source_index,
                    source_count: session.plan().sources.len(),
                    source_id: source.id.clone(),
                    repeat_index,
                    repeat_count: session.plan().repeat_count,
                });
                let mut inputs: Vec<CaptureInput> = session
                    .plan()
                    .microphones
                    .iter()
                    .map(|mic| CaptureInput {
                        device: mic.device.clone(),
                        channel: mic.input_channel,
                    })
                    .collect();
                // The loopback rides the same capture call so it shares the
                // take timeline; CTC assembly aligns RoomEQ to it later and
                // localization reads its electrical latency from it. Record
                // whenever the route is declared, not only for CTC sessions.
                let loopback_index = if let Some(route) = session.plan().loopback.as_ref() {
                    inputs.push(CaptureInput {
                        device: route.device.clone(),
                        channel: route.input_channel,
                    });
                    Some(inputs.len() - 1)
                } else {
                    None
                };
                let mut captured = capture(
                    MultiCaptureRequest {
                        inputs,
                        output_device: session.plan().output_device.clone(),
                        output_channel: source.output_channel,
                        output_stream_width: plan_output_stream_width(session),
                        output_overrides: [
                            manifest.stimulus.start_chirp_offset,
                            manifest.stimulus.end_chirp_offset,
                        ]
                        .into_iter()
                        .map(|start_frame| CaptureOutputSegment {
                            start_frame,
                            end_frame: start_frame + manifest.stimulus.chirp_samples,
                            channel: manifest
                                .timing_reference_output_channel
                                .unwrap_or(source.output_channel),
                        })
                        .collect(),
                        sample_rate_hz: session.plan().sample_rate_hz,
                        stimulus: stimulus.samples.clone(),
                    },
                    cancel,
                )?
                .into_session()?;
                let expected_inputs =
                    session.plan().microphones.len() + usize::from(loopback_index.is_some());
                if captured.sample_rate_hz != session.plan().sample_rate_hz
                    || captured.recordings.len() != expected_inputs
                    || captured.input_sample_formats.len() != expected_inputs
                    || captured.input_device_ids.len() != expected_inputs
                    || captured.input_device_ids.iter().any(String::is_empty)
                    || captured.output_device_id.is_empty()
                    || captured.recordings.iter().any(|samples| {
                        samples.samples < stimulus.samples.len()
                            || samples.samples > crate::limits::MAX_CAPTURE_FRAMES
                    })
                {
                    return Err(
                        "capture backend returned mismatched rate, channels, or invalid samples"
                            .into(),
                    );
                }
                let mut group_takes = Vec::with_capacity(session.plan().microphones.len());
                for (mic_index, (mic, samples)) in session
                    .plan()
                    .microphones
                    .iter()
                    .zip(&mut captured.recordings)
                    .enumerate()
                {
                    // Numeric names avoid collisions and path traversal in user labels.
                    let wav_file = format!(
                        "repeat-{repeat_index:02}-source-{source_index:02}-mic-{mic_index:02}-raw.wav"
                    );
                    samples.save(&output_directory.join(&wav_file), captured.sample_rate_hz)?;
                    group_takes.push(RawCaptureTake {
                        take_id: stable_take_id(&source.id, &mic.id, repeat_index),
                        repeat_index,
                        device_id: captured.input_device_ids[mic_index].clone(),
                        output_device_id: captured.output_device_id.clone(),
                        source_id: source.id.clone(),
                        microphone_id: mic.id.clone(),
                        wav_file,
                        samples: samples.samples,
                        input_sample_format: captured.input_sample_formats[mic_index].clone(),
                        output_sample_format: captured.output_sample_format.clone(),
                        peak_amplitude: samples.peak_amplitude,
                        clipped_samples: samples.clipped_samples,
                    });
                }
                let group_loopback = if let Some(loopback) = loopback_index {
                    let samples = &mut captured.recordings[loopback];
                    let wav_file = format!(
                        "repeat-{repeat_index:02}-source-{source_index:02}-loopback-raw.wav"
                    );
                    samples.save(&output_directory.join(&wav_file), captured.sample_rate_hz)?;
                    Some(CaptureLoopbackTake {
                        repeat_index,
                        source_id: source.id.clone(),
                        wav_file,
                        samples: samples.samples,
                        device_id: captured.input_device_ids[loopback].clone(),
                        input_sample_format: captured.input_sample_formats[loopback].clone(),
                        peak_amplitude: samples.peak_amplitude,
                        clipped_samples: samples.clipped_samples,
                    })
                } else {
                    None
                };
                manifest.takes.extend(group_takes);
                if let Some(loopback_take) = group_loopback {
                    manifest.loopback_files.push(loopback_take);
                }
                save_manifest(output_directory, &mut manifest)?;
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => {
            if cancel.load(Ordering::Relaxed) {
                manifest.status = RawCaptureStatus::Cancelled;
                manifest.error = Some("cancelled".into());
                save_manifest(output_directory, &mut manifest)?;
                return Err("cancelled".into());
            }
            manifest.status =
                if manifest.plan.probe.is_some() || manifest.plan.bass_anchor.is_some() {
                    RawCaptureStatus::Capturing
                } else {
                    RawCaptureStatus::RawComplete
                };
            let phase = if manifest.status == RawCaptureStatus::RawComplete {
                CapturePhase::Complete
            } else {
                CapturePhase::AwaitingAuxiliary
            };
            checkpoint::set_phase(&mut manifest, phase);
            save_manifest(output_directory, &mut manifest)?;
            Ok(manifest)
        }
        Err(error) => {
            manifest.status = if error == "cancelled" || error.starts_with("cancelled; ") {
                RawCaptureStatus::Cancelled
            } else {
                RawCaptureStatus::Failed
            };
            manifest.error = Some(error.clone());
            save_manifest(output_directory, &mut manifest)
                .map_err(|save_error| format!("{error}; additionally {save_error}"))?;
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests;
