// Rust guideline compliant 2026-02-21

use super::consts::CANCELLED_ERR;
use super::consts::MIN_REPEAT_SWEEPS;
use super::misc::check_capture_clipping;
use super::quality::CaptureAnalysis;
use super::quality::{
    DriftAction, build_capture_quality, check_lag_lock, drift_action, log_capture_quality,
};
use super::types::{CancelFlag, cancel_requested};
use super::write::write_wav_file;
use super::write::{interpolate_log_frequency_grid, write_analysis_csv_extended};
use crate::quality::{
    QualityFinding, QualityMethod, QualityMetric, QualityPolicy, QualityThreshold, QualityUnit,
    ThresholdComparison,
};
use math_audio_dsp::analysis::{
    ClockDriftEstimate, LagEstimate, MeasurementQualityConfig, MicrophoneCompensation,
    analyze_recording_with_lag,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Pause between repeat-sweep takes, letting the room decay and the device
/// streams settle between play/record cycles.
const INTER_TAKE_SETTLE_MS: u64 = 300;

/// Minimum pre-sweep room-noise window (samples) for a usable noise-floor
/// estimate (~43 ms at 48 kHz). Below this the column/report input is
/// omitted rather than fabricated from a handful of samples.
const MIN_NOISE_FLOOR_WINDOW_SAMPLES: usize = 2048;

#[allow(clippy::too_many_arguments)]
fn sweep_failure(
    error: &str,
    recorder: &impl super::SweepRecorder,
    recording: Option<&Path>,
    output_channel: u16,
    output_selector: Option<&str>,
    frames: usize,
    take_index: usize,
) -> String {
    super::continuity::report_error(
        recording.map(super::continuity::recording_parent),
        &super::continuity::FailureEvidence {
            version: 1,
            error,
            timeline_origin: "frame zero is the first input callback frame; positions are not stimulus offsets",
            output_device_id: None,
            output_device_selector: output_selector,
            take_index: Some(take_index),
            capture_kind: "sweep",
            output_channels: &[output_channel],
            output_channel,
            stimulus_frames: frames,
            inputs: recorder.transport_evidence(),
        },
    )
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "The positive resampling ratio rounds the allocated reference length up to whole output frames."
)]
pub(super) fn resample_reference_signal(
    signal: &[f32],
    source_rate: u32,
    target_rate: u32,
) -> Result<Vec<f32>, String> {
    use audioadapter_buffers::direct::SequentialSliceOfVecs;
    use rubato::{
        Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
        WindowFunction, calculate_cutoff,
    };

    const CHUNK_SIZE: usize = 1_024;

    if source_rate == target_rate {
        return Ok(signal.to_vec());
    }
    if signal.is_empty() {
        return Ok(Vec::new());
    }

    // Same sinc configuration as the engine resampler's Medium preset
    // (128-tap BlackmanHarris2, linear phase-table interpolation, 256x
    // oversampling). Fixed-ratio offline use never touches the plugin's
    // dynamic cutoff bank, so plain construction reproduces its output.
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: Some(calculate_cutoff(128, WindowFunction::BlackmanHarris2)),
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = Async::<f32>::new_sinc(
        f64::from(target_rate) / f64::from(source_rate),
        2.0,
        &params,
        CHUNK_SIZE,
        1,
        FixedAsync::Input,
    )
    .map_err(|e| format!("Failed to create resampler: {e:?}"))?;
    let expected_len =
        (signal.len() as f64 * f64::from(target_rate) / f64::from(source_rate)).ceil() as usize;
    let filter_delay = resampler.output_delay();
    let aligned_end = filter_delay.saturating_add(expected_len);
    let mut output_samples = Vec::with_capacity(aligned_end + CHUNK_SIZE);

    // FixedAsync::Input consumes exact chunks; pad the short tail with
    // zeros (equivalent to the plugin's residual-plus-silence drain,
    // whose following input is silence anyway).
    let padded_len = signal.len().div_ceil(CHUNK_SIZE) * CHUNK_SIZE;
    let mut padded = Vec::with_capacity(padded_len);
    padded.extend_from_slice(signal);
    padded.resize(padded_len, 0.0);
    let (chunks, _) = padded.as_chunks::<CHUNK_SIZE>();
    let out_max = resampler.output_frames_max();
    let mut input_buf = vec![vec![0.0f32; CHUNK_SIZE]];
    let mut output_buf = vec![vec![0.0f32; out_max]];
    for chunk in chunks {
        input_buf[0].copy_from_slice(chunk);
        let input_adapter = SequentialSliceOfVecs::new(&input_buf, 1, CHUNK_SIZE)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        let mut output_adapter = SequentialSliceOfVecs::new_mut(&mut output_buf, 1, out_max)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        let (_, produced) = resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, None)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        output_samples.extend_from_slice(&output_buf[0][..produced]);
    }

    // Feed silence until rubato has emitted the complete valid tail. Trimming
    // its output-domain filter delay then aligns sample zero while retaining
    // exactly the duration represented by the original reference.
    input_buf[0].fill(0.0);
    while output_samples.len() < aligned_end {
        let input_adapter = SequentialSliceOfVecs::new(&input_buf, 1, CHUNK_SIZE)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        let mut output_adapter = SequentialSliceOfVecs::new_mut(&mut output_buf, 1, out_max)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        let (_, produced) = resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, None)
            .map_err(|e| format!("Resampling failed: {e:?}"))?;
        if produced == 0 {
            return Err("Resampler made no progress while draining its filter tail".to_string());
        }
        output_samples.extend_from_slice(&output_buf[0][..produced]);
    }

    Ok(output_samples[filter_delay..aligned_end].to_vec())
}

/// One raw play/record cycle of the sweep-capture machinery: the captured
/// mono buffer plus the capture-side diagnostics needed downstream.
struct RawSweepTake {
    /// Raw mono capture (NOT drift-corrected) at `analysis_sample_rate`.
    recorded: Vec<f32>,
    /// The input sample rate actually negotiated with the device.
    analysis_sample_rate: u32,
    /// Input samples dropped this take because the capture ring buffer
    /// filled (R6).
    dropped_samples: u64,
}

/// One play/record cycle capturing all mics at once (multi-mic variant of
/// [`RawSweepTake`]).
struct RawSweepTakeMulti {
    /// Raw mono capture per mic (same order as the requested input channels).
    recorded_per_mic: Vec<Vec<f32>>,
    /// The input sample rate actually negotiated with the device.
    analysis_sample_rate: u32,
    /// Shared overrun counter across all mic ring buffers (R6).
    dropped_samples: u64,
}

/// Apply a playback-stop result: a stop failure is fatal only when the
/// capture was NOT cancelled. On cancel, the error is logged and ignored so
/// the caller's `CANCELLED_ERR` always wins over a secondary "Failed to stop
/// playback" (Task 10).
pub(super) fn cancel_aware_stop(
    stop_result: Result<(), impl std::fmt::Display>,
    cancelled: bool,
) -> Result<(), String> {
    match stop_result {
        Ok(()) => Ok(()),
        Err(e) if cancelled => {
            log::warn!("Ignoring playback-stop failure after cancellation: {e}");
            Ok(())
        }
        Err(e) => Err(format!("Failed to stop playback: {e}")),
    }
}

/// Perform one play/record capture cycle using the given playback
/// backend for output and the given recorder backend for input.
///
/// Plays back a signal to a specific output channel while simultaneously
/// recording from a specific input channel, and returns the raw captured
/// buffer after the capture gates (cancel, silence, clipping). Analysis and
/// the per-take quality pipeline live in [`analyze_sweep_takes`].
///
/// `cancel` is a cooperative cancellation flag (see [`CancelFlag`]): when
/// set, the capture stops the streams and returns
/// `Err(CANCELLED_ERR)` ("cancelled").
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sample counts convert to floating-point seconds and RMS normalization for capture diagnostics."
)]
fn capture_sweep_take(
    playback: &mut impl super::playback::SweepPlayback,
    recorder: &mut impl super::recorder::SweepRecorder,
    temp_wav_path: &Path,
    reference_signal: &[f32],
    sample_rate: u32,
    output_channel: u16,
    input_channel: u16,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    cancel: Option<&CancelFlag>,
) -> Result<RawSweepTake, String> {
    let take = super::acquire::capture(
        playback,
        recorder,
        super::acquire::CaptureRequest {
            wav: temp_wav_path,
            frames: reference_signal.len(),
            rate: sample_rate,
            output_channel,
            input_channels: &[input_channel],
            output_device: output_device_name,
            input_device: input_device_name,
        },
        cancel,
    )?;
    if take.recorded_per_channel.len() != 1 {
        return Err(format!(
            "[record_and_analyze] Recorder returned {} channels for 1 requested — capture corrupted",
            take.recorded_per_channel.len()
        ));
    }
    let mut per_channel = take.recorded_per_channel;
    let input_samples = per_channel.swap_remove(0);
    // Use the actual input sample rate for duration/WAV/analysis calculations
    let analysis_sample_rate = take.analysis_sample_rate;
    let dropped_samples = take.dropped_samples;
    let recorded_duration = input_samples.len() as f64 / f64::from(analysis_sample_rate);
    log::info!(
        "[record_and_analyze] Total recorded: {} samples ({:.2}s at {}Hz)",
        input_samples.len(),
        recorded_duration,
        analysis_sample_rate,
    );

    if input_samples.is_empty() {
        return Err("No samples were recorded".to_string());
    }

    // Diagnostic: check recorded signal statistics
    let max_amplitude = input_samples
        .iter()
        .map(|s| s.abs())
        .fold(0.0_f32, f32::max);
    let rms = recorded_rms(&input_samples);
    let rms_db = if rms > 0.0 {
        20.0 * rms.log10()
    } else {
        f32::NEG_INFINITY
    };
    log::info!(
        "[record_and_analyze] Recorded signal: max={max_amplitude:.6}, RMS={rms:.6} ({rms_db:.1} dBFS)",
    );
    if max_amplitude < 1e-6 {
        // Consistent with the aux capture path (`play_per_channel_and_record_mono`):
        // a silent take must not silently succeed and feed garbage to roomeq.
        return Err(format!(
            "[record_and_analyze] Recording appears silent (peak {max_amplitude:.6}). Check mic, input channel, and output device availability."
        ));
    }
    if rms_db < -60.0 {
        log::warn!(
            "[record_and_analyze] WARNING: Recorded signal is very quiet ({rms_db:.1} dBFS RMS)"
        );
    }
    // Refuse hard-clipped takes; warn on moderate clipping.
    check_capture_clipping(&input_samples, "record_and_analyze")?;

    Ok(RawSweepTake {
        recorded: input_samples,
        analysis_sample_rate,
        dropped_samples,
    })
}

/// One play/record cycle capturing all `input_channels` simultaneously
/// (multi-mic variant of [`capture_sweep_take`]). Applies the capture gates
/// (cancel, silence, clipping) per mic; analysis lives in
/// [`analyze_sweep_takes`].
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sample counts convert to f64 seconds only for capture progress and diagnostics."
)]
fn capture_sweep_take_multi(
    playback: &mut impl super::playback::SweepPlayback,
    recorder: &mut impl super::recorder::SweepRecorder,
    temp_wav_path: &Path,
    reference_signal: &[f32],
    sample_rate: u32,
    output_channel: u16,
    input_channels: &[u16],
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    cancel: Option<&CancelFlag>,
) -> Result<RawSweepTakeMulti, String> {
    let num_mics = input_channels.len();
    let take = super::acquire::capture(
        playback,
        recorder,
        super::acquire::CaptureRequest {
            wav: temp_wav_path,
            frames: reference_signal.len(),
            rate: sample_rate,
            output_channel,
            input_channels,
            output_device: output_device_name,
            input_device: input_device_name,
        },
        cancel,
    )?;
    if take.recorded_per_channel.len() != num_mics {
        return Err(format!(
            "[record_and_analyze_multi] Recorder returned {} channels for {num_mics} requested — capture corrupted",
            take.recorded_per_channel.len()
        ));
    }

    // --- Gate each mic channel ---
    let analysis_sample_rate = take.analysis_sample_rate;
    let dropped_samples = take.dropped_samples;

    let mut recorded_per_mic = Vec::with_capacity(num_mics);
    for (mic_i, recorded) in take.recorded_per_channel.into_iter().enumerate() {
        let recorded_duration = recorded.len() as f64 / f64::from(analysis_sample_rate);
        log::info!(
            "[record_and_analyze_multi] Mic {}: {} samples ({:.2}s)",
            mic_i,
            recorded.len(),
            recorded_duration,
        );

        if recorded.is_empty() {
            return Err(format!("No samples recorded on mic {mic_i}"));
        }

        // Consistent with the single-mic sweep path and the aux capture
        // path: a silent take must not silently succeed.
        let peak = recorded.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        if peak < 1e-6 {
            return Err(format!(
                "[record_and_analyze_multi] Mic {mic_i} recording appears silent (peak {peak:.6}). Check mic, input channel, and output device availability."
            ));
        }
        // Refuse hard-clipped takes; warn on moderate clipping.
        check_capture_clipping(&recorded, &format!("record_and_analyze_multi mic {mic_i}"))?;

        recorded_per_mic.push(recorded);
    }

    Ok(RawSweepTakeMulti {
        recorded_per_mic,
        analysis_sample_rate,
        dropped_samples,
    })
}

/// Per-take clock-drift bookkeeping: the ppm-normalized estimate, whether
/// correction was applied, and the severe-drift advisory with its |ppm|.
type TakeDrift = (Option<ClockDriftEstimate>, bool, Option<(f64, String)>);

/// Timing-chirp information for per-take drift estimation, when the take
/// carries identical chirps at both ends (`capture_session` plans). The
/// template is correlated inside windows around the coarse expected
/// positions; `spacing_samples` is the exact stimulus-clock chirp distance.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChirpTiming<'a> {
    /// Identical start/end timing-chirp template.
    pub template: &'a [f32],
    /// Coarse take-clock position of the start chirp (schedule + lag lock).
    pub expected_start_samples: usize,
    /// Coarse take-clock position of the end chirp.
    pub expected_end_samples: usize,
    /// Exact stimulus-clock distance between the chirps, in samples.
    pub spacing_samples: f64,
}

/// Estimate clock drift on one take and, when warranted, time-rescale it
/// before averaging/analysis. Returns the (possibly corrected) take and its
/// [`TakeDrift`] bookkeeping. Drift alone never fails the take.
///
/// Drift needs identical timing chirps at both take ends; chirpless takes
/// (`chirps == None`) skip estimation honestly with drift `None` — without
/// chirps there is no unbiased drift source (two-window drift never
/// worked: degenerate locks on dense audio, IR-centroid bias when honest;
/// see `docs/bug-math-dsp-lag-f32-absorption.md`). Plans with timing
/// chirps are the drift path.
///
/// Two guards against garbage estimates (task-8 review A1):
/// - estimates above [`super::quality::DRIFT_IMPLAUSIBLE_PPM`] are physically
///   implausible for an audio clock and are never applied;
/// - after a successful `correct_clock_drift` the corrected take must still
///   lock onto the reference ([`correction_keeps_lock`]); if the lock
///   collapses the estimate was wrong, not the clock, and the correction is
///   discarded (the raw take is kept, the advisory still stands).
pub(super) fn correct_take_clock_drift<'a>(
    recorded: &'a [f32],
    analysis_reference: &[f32],
    analysis_sample_rate: u32,
    log_tag: &str,
    chirps: Option<ChirpTiming<'_>>,
) -> (Cow<'a, [f32]>, TakeDrift) {
    let Some(chirps) = chirps else {
        log::debug!(
            "[{log_tag}] No timing chirps — skipping clock-drift estimation (chirpless takes have no unbiased drift source)"
        );
        return (Cow::Borrowed(recorded), (None, false, None));
    };
    let drift = math_audio_dsp::analysis::estimate_clock_drift(
        chirps.template,
        recorded,
        chirps.expected_start_samples,
        chirps.expected_end_samples,
        chirps.spacing_samples,
        analysis_sample_rate,
    )
    .ok();
    if let Some(estimate) = drift.as_ref() {
        log::debug!(
            "[{log_tag}] Drift fit: start_lag={} end_lag={} confidence={:.3} ppm={:.1}",
            estimate.start_lag_samples,
            estimate.end_lag_samples,
            estimate.confidence,
            estimate.ppm,
        );
    }
    match (drift_action(drift.as_ref()), drift) {
        (DriftAction::None, _) | (_, None) => (Cow::Borrowed(recorded), (drift, false, None)),
        (DriftAction::Implausible, Some(estimate)) => {
            log::warn!(
                "[{log_tag}] Clock-drift estimate {:.0} ppm is physically implausible for an \
                 audio clock — skipping correction",
                estimate.ppm,
            );
            let advisory = (
                estimate.ppm.abs(),
                format!(
                    "clock drift estimate of {:.0} ppm is physically implausible for an audio \
                     clock — correction skipped; check the capture for dropouts or a wrong \
                     reference signal",
                    estimate.ppm,
                ),
            );
            (
                Cow::Borrowed(recorded),
                (Some(estimate), false, Some(advisory)),
            )
        }
        (action, Some(estimate)) => {
            log::warn!(
                "[{log_tag}] Clock drift {:.1} ppm detected (split DAC/ADC clocks, e.g. USB mic) — correcting capture before analysis",
                estimate.ppm,
            );
            let advisory = (action == DriftAction::CorrectAndAdvise).then(|| {
                (
                    estimate.ppm.abs(),
                    format!(
                        "clock drift {:.1} ppm exceeds {:.0} ppm — long sweeps on split-clock \
                         setups (separate DAC/ADC, e.g. USB mic) smear HF phase even after \
                         correction; prefer a single audio device or a loopback reference",
                        estimate.ppm,
                        super::quality::DRIFT_SEVERE_PPM,
                    ),
                )
            });
            match math_audio_dsp::analysis::correct_clock_drift(recorded, &estimate) {
                Ok(corrected) => {
                    if correction_keeps_lock(
                        analysis_reference,
                        recorded,
                        &corrected,
                        analysis_sample_rate,
                    ) {
                        (Cow::Owned(corrected), (Some(estimate), true, advisory))
                    } else {
                        log::warn!(
                            "[{log_tag}] Clock-drift correction collapsed the lag lock — \
                             discarding the correction and keeping the raw capture"
                        );
                        let discard_message = drift_correction_discard_message(estimate.ppm);
                        let advisory = match advisory {
                            Some((severity, message)) => Some((
                                severity.max(estimate.ppm.abs()),
                                format!("{message}; {discard_message}"),
                            )),
                            None => Some((estimate.ppm.abs(), discard_message)),
                        };
                        (Cow::Borrowed(recorded), (Some(estimate), false, advisory))
                    }
                }
                Err(e) => {
                    log::warn!(
                        "[{log_tag}] Clock-drift correction failed ({e}) — using the uncorrected capture"
                    );
                    (Cow::Borrowed(recorded), (Some(estimate), false, advisory))
                }
            }
        }
    }
}

/// Preserve a take that failed the lag gate next to the analysis WAV.
///
/// "No reliable signal lock" without the take is undebuggable: silence, a
/// wrong channel, and a weak-but-present sweep all fail identically. The raw
/// (pre-correction) take is written best-effort to
/// `<analysis-stem>.nolock-take<N>.wav` and the path is appended to the
/// error; a failed write keeps the original error so evidence handling can
/// never mask the gate.
fn lock_failure_with_evidence(
    log_tag: &str,
    recorded_wav_path: &Path,
    take_index: usize,
    raw: &[f32],
    sample_rate: u32,
    error: String,
) -> String {
    if raw.is_empty() {
        return error;
    }
    let stem = recorded_wav_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("take");
    let name = format!("{stem}.nolock-take{}.wav", take_index + 1);
    let path = recorded_wav_path
        .parent()
        .map_or_else(|| PathBuf::from(&name), |parent| parent.join(&name));
    match super::write::write_wav_file(&path, raw, sample_rate, 1) {
        Ok(()) => format!("{error} (raw take preserved at {})", path.display()),
        Err(write_error) => {
            log::warn!(
                "[{log_tag}] Could not preserve unlocked take at {} ({write_error})",
                path.display()
            );
            error
        }
    }
}

/// Explain a rejected clock-drift correction in the quality report. This is
/// deliberately separate from the log message: callers surface the returned
/// `CaptureAnalysis::quality.issues` to the user, and a plain `Correct` drift
/// action previously had no issue when lock verification discarded the fix.
pub(super) fn drift_correction_discard_message(ppm: f64) -> String {
    format!(
        "clock drift correction at {ppm:.1} ppm was discarded after lag-lock verification failed; the raw capture was kept and needs review"
    )
}

/// Correct-then-verify (task-8 review A1): a correction is kept only when the
/// corrected take still locks onto the reference like the raw take did:
///
/// - the lag-lock confidence must not collapse (less than half the raw
///   take's) nor fall below the quality gate's minimum while the raw take
///   passed it;
/// - the bulk lag must stay put: a drift correction preserves the capture's
///   start, so the lock point can move by at most a small tolerance
///   (20 ms). A wild shift means the "correction" mangled the take.
///
/// A garbage drift estimate can stretch a clean take out of lock; this check
/// catches that without relying on downstream MAD rejection. Confidence alone
/// is not sufficient — the estimator reports spuriously high confidence on
/// pure noise, but at a meaningless lag.
pub(super) fn correction_keeps_lock(
    reference: &[f32],
    raw: &[f32],
    corrected: &[f32],
    sample_rate: u32,
) -> bool {
    // Compare advised locks (full-overlap checked): a correction that only
    // partially locks is suspect. If the raw take never locked there is no
    // good lock to destroy — leave the verdict to the downstream gates
    // (single-take lag gate, MAD).
    let Ok(raw_lock) = super::quality::estimate_lag_or_advise(reference, raw, "drift-verify")
    else {
        return true;
    };
    let Ok(corrected_lock) =
        super::quality::estimate_lag_or_advise(reference, corrected, "drift-verify")
    else {
        return false;
    };
    let minimum = MeasurementQualityConfig::default().minimum_lag_confidence;
    if corrected_lock.confidence < raw_lock.confidence * 0.5 {
        return false;
    }
    if corrected_lock.confidence < minimum && raw_lock.confidence >= minimum {
        return false;
    }
    let lag_tolerance = usize::try_from((sample_rate / 50).max(1)).unwrap_or(usize::MAX); // 20 ms
    corrected_lock.lag_samples.abs_diff(raw_lock.lag_samples) <= lag_tolerance
}

/// REW-style synchronous averaging: align each accepted take at its lag,
/// RMS of a recorded take with f64 accumulation.
///
/// A sequential f32 sum absorbs quiet samples on multi-million-sample
/// takes (16M samples of 0.001 read 0.00097833 in f32 vs the true 0.001),
/// which crosses the -60 dBFS "very quiet" warning threshold spuriously.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Mean-square accumulates in f64; the result is an f32 level."
)]
pub(super) fn recorded_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_square = samples
        .iter()
        .map(|s| f64::from(*s) * f64::from(*s))
        .sum::<f64>()
        / samples.len() as f64;
    mean_square.sqrt() as f32
}

/// Refine the relative lag between an aligned reference take and a candidate
/// take to sub-sample precision using a small local cross-correlation search
/// (`±2` samples) followed by parabolic peak interpolation.
///
/// Returns the fractional sample offset to add to `base_lag` so the candidate
/// aligns with `reference` without `±0.5..1` sample HF comb-filtering.
#[cfg(test)]
pub(super) fn refine_fractional_lag(reference: &[f32], candidate: &[f32], base_lag: usize) -> f64 {
    refine_fractional_lag_signed(reference, candidate, base_lag.cast_signed())
}

/// Signed-lag core of [`refine_fractional_lag`]: aligned reference index
/// `i` maps to candidate index `i + base_lag`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "Window indices are bounded by slice lengths; energies accumulate in f64."
)]
fn refine_fractional_lag_signed(reference: &[f32], candidate: &[f32], base_lag: isize) -> f64 {
    const MAX_SHIFT: isize = 2;
    const SEARCH_LEN: usize = 65_536;
    if reference.len() < 64 || candidate.len() < 64 {
        return 0.0;
    }
    // Search the highest-energy window of the aligned reference, not the
    // window starting at the lag: measurement references begin with seconds
    // of pre-silence, where every shift scores 0 and an arbitrary shift
    // would win (a +2-sample shift nulls 12 kHz at 48 kHz in the average).
    let window_len = reference.len().min(SEARCH_LEN);
    let mut prefix = vec![0.0_f64; reference.len() + 1];
    for (i, sample) in reference.iter().enumerate() {
        prefix[i + 1] = prefix[i] + f64::from(*sample) * f64::from(*sample);
    }
    let mut window_start = 0_usize;
    let mut window_energy = 0.0_f64;
    for start in 0..=(reference.len() - window_len) {
        let energy = prefix[start + window_len] - prefix[start];
        if energy > window_energy {
            window_energy = energy;
            window_start = start;
        }
    }
    if window_energy <= 0.0 {
        return 0.0;
    }
    let ref_window = &reference[window_start..window_start + window_len];
    let mut scores = [f64::NEG_INFINITY; 5]; // shifts -2, -1, 0, +1, +2
    for (idx, shift) in (-MAX_SHIFT..=MAX_SHIFT).enumerate() {
        let cand_start = window_start.cast_signed() + base_lag + shift;
        if cand_start < 0 {
            continue;
        }
        let cand_start = cand_start as usize;
        let len = window_len.min(candidate.len().saturating_sub(cand_start));
        if len < 64 {
            continue;
        }
        let mut dot = 0.0_f64;
        let mut ref_energy = 0.0_f64;
        let mut cand_energy = 0.0_f64;
        for i in 0..len {
            let r = f64::from(ref_window[i]);
            let c = f64::from(candidate[cand_start + i]);
            dot += r * c;
            ref_energy += r * r;
            cand_energy += c * c;
        }
        if ref_energy > 0.0 && cand_energy > 0.0 {
            scores[idx] = dot / (ref_energy * cand_energy).sqrt();
        }
    }
    // First maximum wins; a degenerate (all -inf / non-positive) search
    // means no refinement evidence, so keep the integer lag.
    let mut best_idx = 2_usize;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, score) in scores.iter().enumerate() {
        if *score > best_score {
            best_score = *score;
            best_idx = idx;
        }
    }
    if best_score <= 0.0 {
        return 0.0;
    }
    let best_shift = best_idx.cast_signed() - MAX_SHIFT;
    let frac = if best_idx > 0 && best_idx + 1 < scores.len() {
        let y_prev = scores[best_idx - 1];
        let y_peak = scores[best_idx];
        let y_next = scores[best_idx + 1];
        let denom = y_prev - 2.0 * y_peak + y_next;
        if denom.abs() > 1e-12 && y_peak >= y_prev && y_peak >= y_next {
            (0.5 * (y_prev - y_next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    best_shift as f64 + frac
}

/// Evaluate an 8-tap Hann-windowed sinc fractional-delay sample at `pos`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "Integer floor index is bounds-checked against slice length and tap count is 8."
)]
fn sinc8_sample(samples: &[f32], pos: f64) -> f64 {
    const HALF_TAPS: isize = 4;
    if pos < 0.0 || pos >= samples.len() as f64 {
        return 0.0;
    }
    let center = pos.floor() as isize;
    let frac = pos - center as f64;
    if frac.abs() < 1e-6 {
        return f64::from(samples[center as usize]);
    }
    let mut acc = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    let pi = std::f64::consts::PI;
    for tap in (-HALF_TAPS + 1)..=HALF_TAPS {
        let idx = center + tap;
        if idx < 0 || (idx as usize) >= samples.len() {
            continue;
        }
        let x = frac - tap as f64;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (pi * x).sin() / (pi * x)
        };
        let window = f64::midpoint(1.0, (pi * x / HALF_TAPS as f64).cos());
        let w = sinc * window;
        acc += f64::from(samples[idx as usize]) * w;
        weight_sum += w;
    }
    if weight_sum.abs() > 1e-12 {
        acc / weight_sum
    } else {
        0.0
    }
}

/// Align accepted repeat takes to sub-sample precision against the first
/// accepted take, zero-pad to the common length, and average in the time
/// domain. The result is what gets written to disk and analyzed, so the final
/// curve is consistent with the averaged-complex response used for coherence.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Repeat averaging accumulates in f64 and intentionally returns f32 audio samples."
)]
pub(super) fn average_aligned_takes(
    takes: &[Vec<f32>],
    lag_estimates: &[LagEstimate],
    accepted_indices: &[usize],
) -> Result<Vec<f32>, String> {
    // Lags are signed: a negative lag means the take starts before the
    // reference origin and is zero-padded at the front; a lag at or past
    // the take end leaves no aligned samples and is an error, not a panic.
    let mut common_len = 0_usize;
    for &index in accepted_indices {
        let lag = lag_estimates[index].lag_samples;
        let extent = takes[index].len().cast_signed() - lag;
        if extent <= 0 {
            return Err(format!(
                "repeat-sweep averaging: accepted take {index} has no samples past its lag ({lag})"
            ));
        }
        common_len = common_len.max(extent.cast_unsigned());
    }
    if common_len == 0 {
        return Err(
            "repeat-sweep averaging: no accepted take has samples past its lag".to_string(),
        );
    }
    let ref_idx = accepted_indices[0];
    let ref_lag = lag_estimates[ref_idx].lag_samples;
    let ref_aligned: Vec<f32> = (0..(takes[ref_idx].len().cast_signed() - ref_lag).cast_unsigned())
        .map(|i| {
            let src = i.cast_signed() + ref_lag;
            if src < 0 {
                0.0
            } else {
                takes[ref_idx][src.cast_unsigned()]
            }
        })
        .collect();

    let mut sum = vec![0.0_f64; common_len];
    for &index in accepted_indices {
        let lag = lag_estimates[index].lag_samples;
        let delta = if index == ref_idx {
            0.0
        } else {
            refine_fractional_lag_signed(&ref_aligned, &takes[index], lag)
        };
        if delta.abs() < 1e-4 {
            for (i, out) in sum.iter_mut().enumerate() {
                let src = i.cast_signed() + lag;
                if src >= 0 && src.cast_unsigned() < takes[index].len() {
                    *out += f64::from(takes[index][src.cast_unsigned()]);
                }
            }
        } else {
            let base = lag as f64 + delta;
            let take = &takes[index];
            for (i, out) in sum.iter_mut().enumerate() {
                let pos = base + i as f64;
                if pos >= take.len() as f64 {
                    break;
                }
                *out += sinc8_sample(take, pos);
            }
        }
    }
    let scale = 1.0 / accepted_indices.len() as f64;
    Ok(sum.iter().map(|value| (value * scale) as f32).collect())
}

/// Sibling path preserving a repeat capture's raw (pre-correction) take,
/// e.g. `L.wav` → `L.take2.wav` for the second take.
fn raw_take_wav_path(recorded_wav_path: &Path, take_index: usize) -> PathBuf {
    let stem = recorded_wav_path.file_stem().map_or_else(
        || "recording".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    recorded_wav_path.with_file_name(format!("{stem}.take{}.wav", take_index + 1))
}

/// Remove pre-existing `{stem}.take*.wav` siblings of a capture WAV (task-8
/// review A4): rerunning a session with fewer sweeps would otherwise leave
/// higher-N raw takes from the previous run next to the new averaged WAV.
/// Removal failures are logged and ignored.
fn remove_stale_take_wavs(recorded_wav_path: &Path, log_tag: &str) {
    let stem = recorded_wav_path.file_stem().map_or_else(
        || "recording".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    let prefix = format!("{stem}.take");
    let Some(parent) = recorded_wav_path.parent() else {
        return;
    };
    let entries = match std::fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(e) => {
            log::warn!(
                "[{log_tag}] Could not list {} for stale take-WAV cleanup: {e}",
                parent.display()
            );
            return;
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Match exactly `{stem}.take{N}.wav`: a bare prefix match would also
        // hit unrelated user files like `{stem}.takeaway.wav` (task-10
        // review).
        let is_take_wav = name
            .strip_prefix(&prefix)
            .and_then(|rest| rest.strip_suffix(".wav"))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if is_take_wav && let Err(e) = std::fs::remove_file(entry.path()) {
            log::warn!(
                "[{log_tag}] Could not remove stale take WAV {}: {e}",
                entry.path().display()
            );
        }
    }
}

/// Write a mono capture WAV and verify the round-trip channel count.
fn write_and_verify_mono_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    write_wav_file(path, samples, sample_rate, 1)?;
    let reader =
        hound::WavReader::open(path).map_err(|e| format!("Failed to verify WAV file: {e}"))?;
    if reader.spec().channels != 1 {
        return Err(format!(
            "ERROR: WAV file has {} channels instead of 1 (mono)!",
            reader.spec().channels
        ));
    }
    Ok(())
}

/// Frequency of each bin of a one-sided FFT spectrum (`fft_size/2 + 1` bins,
/// matching math-dsp's `deconvolve_sweep` / noise-floor grids).
#[expect(
    clippy::cast_precision_loss,
    reason = "FFT bin indices and the audio rate are intentionally represented on an f32 frequency grid."
)]
fn fft_bin_frequencies(bin_count: usize, sample_rate: u32) -> Vec<f32> {
    let fft_size = bin_count.saturating_sub(1) * 2;
    if fft_size == 0 {
        return Vec::new();
    }
    (0..bin_count)
        .map(|bin| bin as f32 * sample_rate as f32 / fft_size as f32)
        .collect()
}

/// Index range of FFT bins strictly inside the active stimulus passband
/// `[f_lo, min(f_hi, 0.49 * sample_rate)]`.
///
/// Linear FFT grids extend from DC to Nyquist, so band-limited sweeps (e.g.
/// subwoofers `20..200 Hz` or `20..20 kHz` at 96 kHz) have most bins outside
/// the swept band. Passing those noise-only bins to median coherence / SNR
/// gates causes false failures.
#[expect(
    clippy::cast_precision_loss,
    reason = "Sample rate is converted to f32 for passband clamping on an f32 frequency grid."
)]
fn passband_bin_range(
    freqs: &[f32],
    sweep_range: Option<(f32, f32)>,
    sample_rate: u32,
) -> std::ops::Range<usize> {
    let (raw_lo, raw_hi) = sweep_range.map_or((20.0_f32, 20_000.0_f32), |(a, b)| {
        if a <= b { (a, b) } else { (b, a) }
    });
    let lo = raw_lo.max(1.0);
    let hi = raw_hi.min(0.49 * sample_rate as f32);
    let start = freqs.partition_point(|&f| f < lo);
    let end = freqs.partition_point(|&f| f <= hi);
    if start < end {
        start..end
    } else {
        0..freqs.len()
    }
}

/// Estimate the deconvolved transfer-function noise floor `20 * log10(|N(f) / X(f)|)`
/// on the `bin_count` one-sided deconvolution FFT grid.
///
/// The deconvolved response `H(f) = Y(f) / X(f)` is dimensionless transfer gain,
/// whereas raw silence spectra are in absolute dBFS. Dividing the Welch room-noise
/// power spectrum (scaled to `capture_len` samples and `accepted_count` averaged
/// takes) by `|X(f)|^2` puts the noise floor into the exact same transfer-function
/// dB units as `measured_db`, so `measured_db - noise_tf_db` is the true spectral
/// SNR and responds accurately to playback level and repeat averaging.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "FFT indices, sample counts, and Hann window angles use f64/usize conversions."
)]
pub(super) fn transfer_function_noise_floor_db(
    silence: &[f32],
    reference: &[f32],
    bin_count: usize,
    capture_len: usize,
    accepted_count: usize,
) -> Vec<f32> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;

    let fft_size = bin_count.saturating_sub(1) * 2;
    if fft_size == 0 || silence.is_empty() || reference.is_empty() {
        return vec![-200.0; bin_count];
    }

    // 1. Estimate two-sided per-sample noise PSD S_w(b) from `silence` via
    //    50%-overlapped Hann-windowed Welch periodograms.
    let seg_len = if silence.len() >= 64 {
        let mut p = 64_usize;
        while p * 2 <= silence.len().min(2048) {
            p *= 2;
        }
        p
    } else {
        silence.len().next_power_of_two().max(2)
    };
    let hop = (seg_len / 2).max(1);
    let mut planner = FftPlanner::<f64>::new();
    let seg_fft = planner.plan_fft_forward(seg_len);
    let seg_bins = seg_len / 2 + 1;
    let window: Vec<f64> = (0..seg_len)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / seg_len as f64).cos()))
        .collect();
    let window_energy: f64 = window.iter().map(|w| w * w).sum::<f64>().max(1e-20);

    let mut psd = vec![0.0_f64; seg_bins];
    let mut buf = vec![Complex::new(0.0_f64, 0.0); seg_len];
    let mut seg_count = 0_usize;
    let mut offset = 0_usize;
    loop {
        if offset + seg_len <= silence.len() {
            for i in 0..seg_len {
                buf[i] = Complex::new(f64::from(silence[offset + i]) * window[i], 0.0);
            }
        } else if seg_count == 0 {
            for i in 0..seg_len {
                let s = silence.get(i).copied().unwrap_or(0.0);
                buf[i] = Complex::new(f64::from(s) * window[i], 0.0);
            }
        } else {
            break;
        }
        seg_fft.process(&mut buf);
        for b in 0..seg_bins {
            psd[b] += buf[b].norm_sqr();
        }
        seg_count += 1;
        if offset + seg_len >= silence.len() {
            break;
        }
        offset += hop;
    }
    let psd_scale = 1.0 / (seg_count.max(1) as f64 * window_energy);
    for value in &mut psd {
        *value *= psd_scale;
    }

    // 2. Reference spectrum |X(k)|^2 on the exact deconvolution FFT grid.
    let ref_fft = planner.plan_fft_forward(fft_size);
    let mut ref_buf = vec![Complex::new(0.0_f64, 0.0); fft_size];
    for (dst, &src) in ref_buf.iter_mut().zip(reference.iter()) {
        dst.re = f64::from(src);
    }
    ref_fft.process(&mut ref_buf);

    // 3. Map S_w onto each deconvolution bin k and divide by K * |X(k)|^2.
    let n_eff = capture_len.max(reference.len()) as f64;
    let k_avg = accepted_count.max(1) as f64;
    let mut out = Vec::with_capacity(bin_count);
    for (k, ref_val) in ref_buf.iter().take(bin_count).enumerate() {
        let pos = (k as f64) * (seg_len as f64) / (fft_size as f64);
        let lo = (pos.floor() as usize).min(seg_bins - 1);
        let hi = (lo + 1).min(seg_bins - 1);
        let frac = pos - lo as f64;
        let s_w = psd[lo] * (1.0 - frac) + psd[hi] * frac;
        let x_mag2 = ref_val.norm_sqr().max(1e-20);
        let tf_noise_power = (n_eff * s_w) / (k_avg * x_mag2);
        let db = if tf_noise_power > 1e-20 {
            10.0 * tf_noise_power.log10()
        } else {
            -200.0
        };
        out.push(db as f32);
    }
    out
}

/// Pre-sweep room-noise window of one take.
///
/// The capture lead-in before the reference's first sample arrives
/// (`take[..lag]`) is room noise; when the reference itself starts with
/// pre-silence (`OctaveSweep`'s default 2 s), that silence is part of the
/// aligned reference content, so the take's noise region extends through
/// `lag + active_reference_start`. Both regions are contiguous, so the
/// window is simply `take[..lag + active_start]` (clamped, and shrunk for
/// negative lags).
fn pre_silence_window<'a>(take: &'a [f32], reference: &[f32], lag: &LagEstimate) -> &'a [f32] {
    let active_start = super::quality::active_reference_start(reference);
    let noise_len = active_start.saturating_add_signed(lag.lag_samples);
    &take[..noise_len.min(take.len())]
}

/// Lag-aligned active (non-padding) content of one take: the reference's
/// active span landed at `lag` in the take. Mirrors
/// [`pre_silence_window`] from the other end — padding must not dilute the
/// broadband signal RMS used by the single-take SNR check. Clamped to the
/// take; empty when nothing overlaps.
pub(super) fn active_take_span<'a>(
    take: &'a [f32],
    reference: &[f32],
    lag: &LagEstimate,
) -> &'a [f32] {
    let start = super::quality::active_reference_start(reference);
    let end = start.saturating_add(super::quality::active_reference_span(reference).len());
    let clamped_start = start.saturating_add_signed(lag.lag_samples).min(take.len());
    let clamped_end = end.saturating_add_signed(lag.lag_samples).min(take.len());
    if clamped_end <= clamped_start {
        return &[];
    }
    &take[clamped_start..clamped_end]
}

/// Longest pre-sweep room-noise window across the accepted takes. The
/// longest single window is the cleanest estimator input — concatenating
/// windows would invent discontinuities at the joins.
fn longest_pre_silence<'a>(
    takes: &'a [Vec<f32>],
    reference: &[f32],
    lag_estimates: &[LagEstimate],
    accepted_indices: &[usize],
) -> &'a [f32] {
    let mut best: &[f32] = &[];
    for &index in accepted_indices {
        let window = pre_silence_window(&takes[index], reference, &lag_estimates[index]);
        if window.len() > best.len() {
            best = window;
        }
    }
    best
}

/// Detect whether an active sweep reference has a piecewise/non-uniform
/// instantaneous frequency rate (such as `OctaveSweep` from
/// `gen_log_sweep_octave_scaled`) rather than a constant-rate Farina
/// exponential sine sweep.
///
/// Farina's harmonic-impulse separation (`dt_k = T * ln(k) / ln(f2/f1)`) is
/// mathematically valid only when `d(ln f)/dt` is constant across the sweep.
/// On a piecewise octave-scaled sweep, the midpoint instantaneous frequency
/// deviates dramatically from the geometric mean `sqrt(f1 * f2)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Sample counts and zero-crossing counts are converted to f64 for frequency ratios."
)]
pub(super) fn is_nonuniform_sweep_rate(
    reference: &[f32],
    sweep_range: (f32, f32),
    sample_rate: u32,
) -> bool {
    let (f1, f2) = if sweep_range.0 <= sweep_range.1 {
        (f64::from(sweep_range.0), f64::from(sweep_range.1))
    } else {
        (f64::from(sweep_range.1), f64::from(sweep_range.0))
    };
    if !(f1 > 0.0 && f2 > f1 * 2.0 && sample_rate > 0) {
        return false;
    }
    let active = super::quality::active_reference_span(reference);
    if active.len() < 256 {
        return false;
    }
    let start = (active.len() * 45) / 100;
    let end = (active.len() * 55) / 100;
    if end <= start + 8 {
        return false;
    }
    let window = &active[start..end];
    let crossings = window
        .windows(2)
        .filter(|pair| (pair[0] <= 0.0 && pair[1] > 0.0) || (pair[0] >= 0.0 && pair[1] < 0.0))
        .count();
    let duration_s = (end - start) as f64 / f64::from(sample_rate);
    let measured_hz = crossings as f64 / (2.0 * duration_s);
    let ratio = f2 / f1;
    let expected_hz = (f1 / ratio.ln()) * (ratio.powf(0.55) - ratio.powf(0.45)) / 0.10;
    if !expected_hz.is_finite() || expected_hz <= 0.0 {
        return false;
    }
    let rel = measured_hz / expected_hz;
    !(0.70..=1.35).contains(&rel)
}

/// Post-process the raw takes of one channel: per-take clock-drift
/// correction, robust multi-take averaging for repeat captures, WAV/CSV
/// output, and the per-take quality report.
///
/// Order of operations for repeat captures (Task 8): **per-take drift-correct
/// → align → average → analyze**. Drift correction must precede averaging so
/// a drifting take does not smear the synchronous average; lag alignment
/// comes from math-dsp's `average_ess_recordings`, whose per-take
/// `LagEstimate`s also feed the Task-7 lag-lock gate. A take that cannot
/// lock (or fails the confidence gate) aborts the whole set — no retry,
/// mirroring REW's abort semantics: a disconnected mic or a noisy room will
/// not fix itself between takes, and the actionable error reaches the user
/// immediately.
///
/// The WAV at `recorded_wav_path` is exactly what was analyzed: the
/// corrected take for single-sweep captures (Task-7 behavior), or the
/// drift-corrected, lag-aligned, synchronously averaged accepted takes for
/// repeats. Repeat captures additionally preserve each raw (pre-correction)
/// take in a `*.take{N}.wav` sibling so per-take raw data survives.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::too_many_lines,
    reason = "Keep the ordered acquisition and artifact-processing phases together so cleanup and provenance remain explicit."
)]
pub(super) fn analyze_sweep_takes(
    recorded_wav_path: &Path,
    output_csv_path: &Path,
    raw_takes: &[Vec<f32>],
    reference_signal: &[f32],
    sample_rate: u32,
    analysis_sample_rate: u32,
    sweep_range: Option<(f32, f32)>,
    compensation: Option<&MicrophoneCompensation>,
    dropped_samples: u64,
    log_tag: &str,
    cancel: Option<&CancelFlag>,
) -> Result<CaptureAnalysis, String> {
    let check_cancel = || -> Result<(), String> {
        if cancel_requested(cancel) {
            Err(CANCELLED_ERR.into())
        } else {
            Ok(())
        }
    };
    check_cancel()?;
    if dropped_samples != 0 {
        return Err(format!("capture lost {dropped_samples} input samples"));
    }
    if raw_takes.is_empty() {
        return Err(format!("[{log_tag}] No takes were captured"));
    }

    // Bring the reference onto the capture's sample rate before the
    // correlation-based gates (lag lock, clock drift) and the analysis.
    let resampled_reference = (analysis_sample_rate != sample_rate)
        .then(|| resample_reference_signal(reference_signal, sample_rate, analysis_sample_rate))
        .transpose()?;
    let analysis_reference = resampled_reference.as_deref().unwrap_or(reference_signal);
    let single_take = raw_takes.len() == 1;

    // Gate each raw take before drift handling and reuse that estimate for
    // analysis/averaging. Chirpless sweep correction below leaves samples intact.
    let mut corrected_takes = Vec::with_capacity(raw_takes.len());
    let mut per_take_drift: Vec<TakeDrift> = Vec::with_capacity(raw_takes.len());
    let mut take_lags = Vec::with_capacity(raw_takes.len());
    let mut surviving_takes: Vec<&Vec<f32>> = Vec::with_capacity(raw_takes.len());
    let mut lock_errors: Vec<(usize, String)> = Vec::new();
    for (take_index, raw) in raw_takes.iter().enumerate() {
        check_cancel()?;
        let take_tag = if single_take {
            log_tag.to_string()
        } else {
            format!("{log_tag} take {}/{}", take_index + 1, raw_takes.len())
        };
        {
            // Hard gate: no confident cross-correlation peak means the sweep
            // never locked onto the capture — analyzing it would proceed at
            // an arbitrary lag and feed garbage to roomeq (same spirit as
            // the silence gate). The raw take is preserved for post-mortem.
            let lag = (|| {
                let lag = if sweep_range.is_some() {
                    super::quality::estimate_sweep_lag_or_advise(
                        analysis_reference,
                        raw,
                        analysis_sample_rate,
                        &take_tag,
                    )?
                } else {
                    super::quality::estimate_lag_or_advise(analysis_reference, raw, &take_tag)?
                };
                check_lag_lock(&lag, &take_tag)?;
                Ok::<_, String>(lag)
            })();
            match lag {
                Ok(lag) => {
                    take_lags.push(lag);
                    surviving_takes.push(raw);
                }
                Err(error) => {
                    lock_errors.push((take_index, error));
                    continue;
                }
            }
        }
        // Sweep takes carry no timing chirps: drift estimation stays None
        // (chirpless takes have no unbiased drift source; see
        // correct_take_clock_drift).
        let (corrected, take_drift) = correct_take_clock_drift(
            raw,
            analysis_reference,
            analysis_sample_rate,
            &take_tag,
            None,
        );
        per_take_drift.push(take_drift);
        corrected_takes.push(corrected);
    }
    if !lock_errors.is_empty() {
        let min_surviving = if single_take {
            1
        } else {
            MIN_REPEAT_SWEEPS as usize
        };
        if surviving_takes.len() < min_surviving {
            let (take_index, error) = lock_errors.remove(0);
            let take_tag = if single_take {
                log_tag.to_string()
            } else {
                format!("{log_tag} take {}/{}", take_index + 1, raw_takes.len())
            };
            return Err(lock_failure_with_evidence(
                &take_tag,
                recorded_wav_path,
                take_index,
                &raw_takes[take_index],
                analysis_sample_rate,
                error,
            ));
        }
        log::warn!(
            "[{log_tag}] Dropped {} mislocked repeat take(s); continuing with {} locked takes",
            lock_errors.len(),
            surviving_takes.len(),
        );
    }
    // Ordinary chirpless sweeps have no correction: borrow the raw set instead
    // of duplicating every take. Only mixed/actually corrected sets (or sets
    // with dropped mislocked takes) need the owned Vec interface required by
    // the downstream averaging API.
    let corrected_takes: Cow<'_, [Vec<f32>]> = if lock_errors.is_empty()
        && corrected_takes
            .iter()
            .all(|take| matches!(take, Cow::Borrowed(_)))
    {
        Cow::Borrowed(raw_takes)
    } else {
        Cow::Owned(corrected_takes.into_iter().map(Cow::into_owned).collect())
    };

    let lag_for_quality: LagEstimate;
    let analysis_capture: Cow<'_, [f32]>;
    let accepted_count: usize;
    let rejected_count: usize;
    let relevant_takes: Vec<usize>;
    // (frequencies, values) on the deconvolution FFT grid; repeats only.
    let mut coherence_grid: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut measured_grid: Option<(Vec<f32>, Vec<f32>)> = None;
    let mut quality_noise_tf: Option<Vec<f32>> = None;
    #[allow(clippy::needless_late_init)]
    let noise_floor_grid: Option<(Vec<f32>, Vec<f32>)>;
    let noise_floor_unknown_reason: Option<&'static str>;

    if single_take {
        lag_for_quality = take_lags[0];
        analysis_capture = Cow::Borrowed(&corrected_takes[0]);
        accepted_count = 1;
        rejected_count = 0;
        relevant_takes = vec![0];

        let silence = pre_silence_window(&analysis_capture, analysis_reference, &lag_for_quality);
        let valid_noise_window = silence.len() >= MIN_NOISE_FLOOR_WINDOW_SAMPLES;
        noise_floor_unknown_reason = if !valid_noise_window {
            Some("a valid quiet window was unavailable for noise measurement")
        } else if silence.iter().all(|sample| *sample == 0.0) {
            Some("the valid quiet window contains only exact digital zeros")
        } else {
            None
        };
        noise_floor_grid = noise_floor_unknown_reason.is_none().then(|| {
            let values = math_audio_dsp::analysis::estimate_noise_floor_db_from_silence(
                silence,
                analysis_sample_rate,
            );
            (
                fft_bin_frequencies(values.len(), analysis_sample_rate),
                values,
            )
        });
    } else {
        // Robustly align, deconvolve, and median/MAD-average the takes. Any
        // take that cannot lock aborts the set (REW abort semantics).
        let averaged = math_audio_dsp::analysis::average_ess_recordings_with_lags(
            &corrected_takes,
            analysis_reference,
            analysis_sample_rate,
            &take_lags,
        )
        .map_err(|e| {
            format!(
                "[{log_tag}] Repeat-sweep set unusable ({e}) — check mic connection, \
                 input channel, and playback level; background noise may be too high"
            )
        })?;

        // The same accepted estimates were used for alignment above. Keep the
        // defensive quality gate before writing a repeat measurement.
        for (take_index, lag) in averaged.lag_estimates.iter().enumerate() {
            let take_tag = format!("{log_tag} take {}/{}", take_index + 1, raw_takes.len());
            if let Err(error) = check_lag_lock(lag, &take_tag) {
                return Err(lock_failure_with_evidence(
                    &take_tag,
                    recorded_wav_path,
                    take_index,
                    raw_takes.get(take_index).map_or(&[][..], Vec::as_slice),
                    analysis_sample_rate,
                    error,
                ));
            }
        }

        let accepted = &averaged.averaged.accepted_indices;
        let rejected = &averaged.averaged.rejected_indices;
        if !rejected.is_empty() {
            log::warn!(
                "[{log_tag}] Rejected {} of {} takes as median/MAD outliers: {:?}",
                rejected.len(),
                raw_takes.len(),
                rejected,
            );
        }

        analysis_capture = Cow::Owned(average_aligned_takes(
            &corrected_takes,
            &averaged.lag_estimates,
            accepted,
        )?);
        accepted_count = accepted.len();
        rejected_count = rejected.len() + lock_errors.len();
        relevant_takes = accepted.clone();
        lag_for_quality = averaged.lag_estimates[accepted[0]];

        // Measured spectrum + coherence on the shared deconvolution FFT grid.
        let response = &averaged.averaged.response;
        let measured_db: Vec<f32> = response
            .iter()
            .map(|value| {
                let magnitude = value.norm();
                if magnitude > 1e-10 {
                    20.0 * magnitude.log10()
                } else {
                    -200.0
                }
            })
            .collect();
        measured_grid = Some((
            fft_bin_frequencies(response.len(), analysis_sample_rate),
            measured_db,
        ));
        if averaged.averaged.coherence.is_empty() {
            log::info!(
                "[{log_tag}] Coherence unavailable ({accepted_count} accepted takes < 4) — \
                 the CSV column is omitted and autoeq's gate will degrade as designed"
            );
        } else {
            coherence_grid = Some((
                fft_bin_frequencies(averaged.averaged.coherence.len(), analysis_sample_rate),
                averaged.averaged.coherence,
            ));
        }

        let silence = longest_pre_silence(
            &corrected_takes,
            analysis_reference,
            &averaged.lag_estimates,
            accepted,
        );
        let valid_noise_window = silence.len() >= MIN_NOISE_FLOOR_WINDOW_SAMPLES;
        noise_floor_unknown_reason = if !valid_noise_window {
            Some("a valid quiet window was unavailable for noise measurement")
        } else if silence.iter().all(|sample| *sample == 0.0) {
            Some("the valid quiet window contains only exact digital zeros")
        } else {
            None
        };
        noise_floor_grid = noise_floor_unknown_reason.is_none().then(|| {
            let values = math_audio_dsp::analysis::estimate_noise_floor_db_from_silence(
                silence,
                analysis_sample_rate,
            );
            (
                fft_bin_frequencies(values.len(), analysis_sample_rate),
                values,
            )
        });
        quality_noise_tf = noise_floor_unknown_reason.is_none().then(|| {
            transfer_function_noise_floor_db(
                silence,
                analysis_reference,
                response.len(),
                analysis_capture.len(),
                accepted_count,
            )
        });
    }

    // Drift fields/advisory consider only takes that made it into the
    // analysis: a rejected take's pathologies must not flag the session.
    let first_drift = super::quality::usable_drift_estimate(
        relevant_takes.iter().find_map(|&i| per_take_drift[i].0),
    );
    let any_drift_corrected = relevant_takes.iter().any(|&i| per_take_drift[i].1);
    let mut quality_issues: Vec<String> = Vec::new();
    if let Some((_, message)) = relevant_takes
        .iter()
        .filter_map(|&i| per_take_drift[i].2.as_ref())
        .max_by(|l, r| l.0.total_cmp(&r.0))
    {
        quality_issues.push(message.clone());
    }
    // Single takes supply no measured/noise pair, so math-dsp cannot judge
    // their SNR — broadband RMS stands in. Repeat captures get the finer
    // spectral assessment (`minimum_median_snr_db`) instead.
    if single_take {
        let active = active_take_span(&analysis_capture, analysis_reference, &lag_for_quality);
        let silence = pre_silence_window(&analysis_capture, analysis_reference, &lag_for_quality);
        if let Some(issue) = super::quality::snr_warning_issue(active, silence) {
            quality_issues.push(issue);
        }
    }

    // The WAV on disk is exactly what gets analyzed.
    log::info!(
        "[{log_tag}] Writing {} mono samples to WAV file...",
        analysis_capture.len()
    );
    check_cancel()?;
    write_and_verify_mono_wav(recorded_wav_path, &analysis_capture, analysis_sample_rate)?;
    log::info!(
        "[{log_tag}] Wrote {} samples as MONO (1 channel) to {}",
        analysis_capture.len(),
        recorded_wav_path.display()
    );

    // Repeat captures preserve every raw (pre-drift-correction) take next to
    // the averaged WAV so per-take raw data survives for post-mortem (the
    // Task-7 single-take path intentionally keeps its old behavior). Stale
    // `*.takeN.wav` siblings from a previous run with a higher take count
    // are removed first so the directory cannot mix takes from two sessions
    // (task-8 review A4); a failing raw-take write only warns — the averaged
    // WAV/CSV/analysis are already valid at this point (task-8 review A3).
    if !single_take {
        remove_stale_take_wavs(recorded_wav_path, log_tag);
        for (take_index, raw) in raw_takes.iter().enumerate() {
            let raw_path = raw_take_wav_path(recorded_wav_path, take_index);
            if let Err(e) = write_wav_file(&raw_path, raw, analysis_sample_rate, 1) {
                log::warn!(
                    "[{log_tag}] Failed to preserve raw take WAV {} ({e}) — continuing; the averaged measurement is unaffected",
                    raw_path.display()
                );
            }
        }
        log::info!(
            "[{log_tag}] Preserved {} raw take WAV(s) next to {} (*.takeN.wav)",
            raw_takes.len(),
            recorded_wav_path.display()
        );
    }

    // Analyze the recording
    log::debug!("[{log_tag}] Analyzing recording...");
    // The repeat average is already aligned. Reusing its input take's original
    // lag would remove valid response samples; re-estimating could shift it again.
    let analysis_lag = LagEstimate {
        lag_samples: if single_take {
            lag_for_quality.lag_samples
        } else {
            0
        },
        ..lag_for_quality
    };
    let mut analysis = analyze_recording_with_lag(
        recorded_wav_path,
        analysis_reference,
        analysis_sample_rate,
        sweep_range,
        analysis_lag,
    )?;
    // Apply microphone compensation directly to the in-memory analysis so
    // callers (UI, quality checks, retakes) observe the exact same calibrated
    // SPL curve as the CSV written to disk.
    if let Some(comp) = compensation {
        for (freq, spl) in analysis.frequencies.iter().zip(analysis.spl_db.iter_mut()) {
            *spl -= comp.interpolate_at(*freq);
        }
    }

    // Farina harmonic separation assumes a constant logarithmic sweep rate.
    // On piecewise octave-scaled sweeps (`OctaveSweep`), the fixed-lag
    // harmonic windows land inside wrapped room reverb and report bogus THD;
    // clear them so structured quality reports `Unknown` and CSV writes `NaN`.
    if let Some(range) = sweep_range
        && is_nonuniform_sweep_rate(analysis_reference, range, analysis_sample_rate)
    {
        analysis.thd_percent.fill(f32::NAN);
        analysis.harmonic_distortion_db.clear();
    }

    let single_snr_windows = single_take.then(|| {
        (
            active_take_span(&analysis_capture, analysis_reference, &lag_for_quality),
            pre_silence_window(&analysis_capture, analysis_reference, &lag_for_quality),
        )
    });
    let mut quality_findings =
        super::quality::structured_quality_findings(super::quality::QualityAnalysis {
            recorded: &analysis_capture,
            frequencies: &analysis.frequencies,
            thd_percent: &analysis.thd_percent,
            harmonic_distortion_db: &analysis.harmonic_distortion_db,
            fundamental_db: &analysis.spl_db,
            sweep_range,
            active: single_snr_windows.as_ref().map(|(active, _)| *active),
            silence: single_snr_windows.as_ref().map(|(_, silence)| *silence),
            single_take,
        });
    if !single_take && let Some(unknown_reason) = noise_floor_unknown_reason {
        let threshold_db = f64::from(MeasurementQualityConfig::default().minimum_median_snr_db);
        let message =
            "repeat-capture SNR is unavailable: the quiet window contains only digital silence";
        quality_findings.push(QualityFinding::unknown_with_threshold(
            QualityPolicy::SweepAnalysis,
            QualityMetric::BroadbandSnr,
            QualityUnit::Decibels,
            QualityMethod::NoiseSubtractedBandPowerRatio,
            QualityThreshold {
                comparison: ThresholdComparison::AtLeast,
                value: threshold_db,
            },
            unknown_reason,
            Some(
                "capture a quiet interval with measurable room or microphone noise, then repeat"
                    .into(),
            ),
            message,
        ));
        quality_issues.push(message.into());
    }

    // Extended CSV: the FFT-grid curves are log-frequency interpolated onto
    // the analysis grid and appended as `coherence` / `noise_floor_db`
    // columns. Coherence is omitted (not fabricated) when no real multi-take
    // coherence exists.
    let coherence_column = coherence_grid.as_ref().map(|(freqs, values)| {
        interpolate_log_frequency_grid(freqs, values, &analysis.frequencies)
    });
    let noise_floor_column = noise_floor_grid.as_ref().map(|(freqs, values)| {
        let mut interpolated = interpolate_log_frequency_grid(freqs, values, &analysis.frequencies);
        if let Some(comp) = compensation {
            for (freq, floor) in analysis.frequencies.iter().zip(interpolated.iter_mut()) {
                *floor -= comp.interpolate_at(*freq);
            }
        }
        interpolated
    });
    check_cancel()?;
    write_analysis_csv_extended(
        &analysis,
        output_csv_path,
        None,
        coherence_column.as_deref(),
        noise_floor_column.as_deref(),
    )?;
    log::info!(
        "[{log_tag}] Wrote analysis to {}",
        output_csv_path.display()
    );

    // High-distortion advisory from the harmonic-only Farina sweep estimate.
    // The structured finding below keeps invalid or unavailable estimates
    // Unknown instead of turning legacy zero-filled arrays into a pass.
    if let Some(issue) = super::quality::thd_warning_issue(
        &analysis.frequencies,
        &analysis.thd_percent,
        &analysis.spl_db,
        sweep_range,
    ) {
        quality_issues.push(issue);
    }

    // Per-take quality report. Advisory only — the silence/clip/lag gates
    // above already hard-failed unusable takes. Repeat captures supply the
    // real coherence and the measured-spectrum/noise-floor pair band-limited
    // strictly to the active stimulus passband; single takes keep the Task-7
    // None-metrics.
    let (quality_coherence, quality_measured, quality_noise) = if single_take {
        (None, None, None)
    } else {
        let coh_slice = coherence_grid.as_ref().map(|(freqs, values)| {
            let range = passband_bin_range(freqs, sweep_range, analysis_sample_rate);
            &values[range]
        });
        match (&measured_grid, &quality_noise_tf) {
            (Some((measured_freqs, measured_values)), Some(noise_values))
                if measured_values.len() == noise_values.len() =>
            {
                let range = passband_bin_range(measured_freqs, sweep_range, analysis_sample_rate);
                (
                    coh_slice,
                    Some(&measured_values[range.clone()]),
                    Some(&noise_values[range]),
                )
            }
            // The SNR pair must be supplied together or not at all (see
            // build_capture_quality).
            _ => (coh_slice, None, None),
        }
    };
    let quality = build_capture_quality(
        &analysis_capture,
        &lag_for_quality,
        quality_coherence,
        quality_measured,
        quality_noise,
        quality_issues,
    );
    log_capture_quality(&quality, log_tag);

    check_cancel()?;
    Ok(CaptureAnalysis {
        analysis_sample_rate,
        result: analysis,
        quality,
        quality_findings,
        drift: first_drift,
        drift_corrected: any_drift_corrected,
        dropped_samples,
        accepted_count,
        rejected_count,
    })
}

/// Perform recording and analysis using the given playback backend
/// for output and the given recorder backend for input.
///
/// Plays back a signal to a specific output channel while simultaneously
/// recording from a specific input channel, then analyzes the result.
/// Pass [`super::recorder::CpalRecorder`] for hardware capture or an
/// emulated [`super::recorder::SweepRecorder`] for hardware-free tests.
///
/// `num_sweeps` selects the repeat-sweep path (Task 8): N sequential
/// play/record takes are captured (see [`super::consts::DEFAULT_NUM_SWEEPS`]
/// for the recommended default), per-take clock-drift-corrected, robustly
/// averaged (median/MAD outlier rejection + coherence via math-dsp's
/// `average_ess_recordings`), and the averaged capture is analyzed and
/// written to `recorded_wav_path` / `output_csv_path` (the CSV gains real
/// `coherence` and `noise_floor_db` columns). `num_sweeps <= 1` keeps the
/// legacy single-sweep behavior; `num_sweeps == 2` is bumped to
/// [`super::consts::MIN_REPEAT_SWEEPS`] (3) with a warning because two
/// takes cannot reject outliers. A cancelled or gated-out take aborts the
/// whole set (no retry — REW abort semantics).
///
/// After the capture passes the silence/clipping gates it goes through the
/// per-take quality pipeline (see `super::quality`): a hard lag-lock gate,
/// clock-drift estimation with optional correction, and a quality report —
/// all returned in [`CaptureAnalysis`].
///
/// Before the take loop, `super::wake::wake_audio_chain` probes the chain
/// awake (bounded by `super::wake::WAKE_BUDGET_SECS`).
///
/// `cancel` is a cooperative cancellation flag (see [`CancelFlag`]): when
/// set, the capture stops the streams and returns
/// `Err(CANCELLED_ERR)` ("cancelled") instead of analyzing.
/// Native transport failures save `capture-loss-*.json` beside the requested
/// recording. The error names the report; cancellation keeps its exact marker.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
pub fn record_and_analyze_with_recorder(
    playback: &mut impl super::playback::SweepPlayback,
    recorder: &mut impl super::recorder::SweepRecorder,
    temp_wav_path: &Path,
    recorded_wav_path: &Path,
    reference_signal: &[f32],
    sample_rate: u32,
    output_csv_path: &Path,
    output_channel: u16,
    input_channel: u16,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    microphone_compensation_path: Option<&str>,
    sweep_range: Option<(f32, f32)>,
    num_sweeps: u16,
    cancel: Option<CancelFlag>,
) -> Result<CaptureAnalysis, String> {
    use std::thread::sleep;
    use std::time::Duration;

    // N=2 gives math-dsp's median/MAD rejection zero breakdown power (both
    // takes always pass), so one corrupt take would poison the average —
    // bump to the smallest count that can reject a single bad take.
    let num_sweeps = match num_sweeps.max(1) {
        1 => 1_usize,
        2 => {
            log::warn!(
                "[record_and_analyze] num_sweeps=2 has no outlier rejection; using {MIN_REPEAT_SWEEPS}"
            );
            MIN_REPEAT_SWEEPS as usize
        }
        n => n as usize,
    };
    // Validate and load microphone compensation before opening audio devices
    // so a malformed calibration file fails immediately rather than after
    // recording all sweeps.
    let compensation = if let Some(comp_path) = microphone_compensation_path {
        log::info!("[record_and_analyze] Loading microphone compensation from {comp_path:?}");
        Some(MicrophoneCompensation::from_file(Path::new(comp_path))?)
    } else {
        None
    };

    super::wake::wake_audio_chain(
        playback,
        recorder,
        sample_rate,
        reference_signal
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0_f32, f32::max),
        output_channel,
        input_channel,
        output_device_name,
        input_device_name,
        cancel.as_ref(),
        Duration::from_secs_f64(super::wake::WAKE_BUDGET_SECS),
        "record_and_analyze",
    )?;
    let mut takes = Vec::with_capacity(num_sweeps);
    let mut dropped_samples = 0_u64;
    let mut analysis_sample_rate = sample_rate;
    for take_index in 0..num_sweeps {
        if take_index > 0 {
            sleep(Duration::from_millis(INTER_TAKE_SETTLE_MS));
        }
        if num_sweeps > 1 {
            log::info!(
                "[record_and_analyze] Sweep take {}/{}",
                take_index + 1,
                num_sweeps
            );
        }
        let take = capture_sweep_take(
            playback,
            recorder,
            temp_wav_path,
            reference_signal,
            sample_rate,
            output_channel,
            input_channel,
            output_device_name,
            input_device_name,
            cancel.as_ref(),
        )
        .map_err(|error| {
            sweep_failure(
                &error,
                recorder,
                Some(recorded_wav_path),
                output_channel,
                output_device_name,
                reference_signal.len(),
                take_index,
            )
        })?;
        dropped_samples = dropped_samples.saturating_add(take.dropped_samples);
        // Guard against the device renegotiating its sample rate mid-set
        // (task-8 review A5): takes at mixed rates would be averaged and
        // deconvolved as if at one rate.
        if take_index == 0 {
            analysis_sample_rate = take.analysis_sample_rate;
        } else if take.analysis_sample_rate != analysis_sample_rate {
            return Err(format!(
                "[record_and_analyze] Input device renegotiated its sample rate mid-capture \
                 ({} Hz → {} Hz at take {}) — aborting the set; check the device connection",
                analysis_sample_rate,
                take.analysis_sample_rate,
                take_index + 1,
            ));
        }
        takes.push(take.recorded);
    }

    analyze_sweep_takes(
        recorded_wav_path,
        output_csv_path,
        &takes,
        reference_signal,
        sample_rate,
        analysis_sample_rate,
        sweep_range,
        compensation.as_ref(),
        dropped_samples,
        "record_and_analyze",
        cancel.as_ref(),
    )
}

/// Perform recording and analysis using the given playback backend
/// for output and cpal for recording.
///
/// Hardware equivalent of [`record_and_analyze_with_recorder`] with a
/// [`super::recorder::CpalRecorder`]; emulated callers pass their own
/// [`super::recorder::SweepRecorder`] to the `_recorder` variant instead.
/// See [`record_and_analyze_with_recorder`] for the take pipeline.
///
/// `cancel` is a cooperative cancellation flag (see [`CancelFlag`]): when
/// set, the capture stops the streams and returns
/// `Err(CANCELLED_ERR)` ("cancelled") instead of analyzing.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "capture-io")]
pub fn record_and_analyze_with(
    playback: &mut impl super::playback::SweepPlayback,
    temp_wav_path: &Path,
    recorded_wav_path: &Path,
    reference_signal: &[f32],
    sample_rate: u32,
    output_csv_path: &Path,
    output_channel: u16,
    input_channel: u16,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    microphone_compensation_path: Option<&str>,
    sweep_range: Option<(f32, f32)>,
    num_sweeps: u16,
    cancel: Option<CancelFlag>,
) -> Result<CaptureAnalysis, String> {
    let mut recorder = super::recorder::CpalRecorder::new("record_and_analyze");
    record_and_analyze_with_recorder(
        playback,
        &mut recorder,
        temp_wav_path,
        recorded_wav_path,
        reference_signal,
        sample_rate,
        output_csv_path,
        output_channel,
        input_channel,
        output_device_name,
        input_device_name,
        microphone_compensation_path,
        sweep_range,
        num_sweeps,
        cancel,
    )
}

/// Record and analyze capturing multiple input channels simultaneously.
///
/// Plays the signal on `output_channel` and records from all `input_channels` at once,
/// using the given playback backend for output and the given recorder backend for
/// input. Pass [`super::recorder::CpalRecorder`] for hardware capture or an
/// emulated [`super::recorder::SweepRecorder`] for hardware-free tests.
/// Returns one [`CaptureAnalysis`] per input channel (same order as `input_channels`):
/// the math-dsp analysis plus a per-mic quality report (lag-confidence gate,
/// clock-drift estimate/correction, capture diagnostics — see `super::quality`).
/// Each channel's WAV and CSV are written to `recorded_wav_paths` / `csv_paths`.
///
/// `num_sweeps` selects the repeat-sweep path (Task 8): each take is one
/// play/record cycle capturing ALL mics simultaneously; per mic the takes
/// are then drift-corrected, robustly averaged, and analyzed exactly like
/// [`record_and_analyze_with_recorder`]. `num_sweeps <= 1` keeps the legacy
/// single-sweep behavior; `num_sweeps == 2` is bumped to 3 (see
/// [`record_and_analyze_with_recorder`]).
/// A cancelled or gated-out take aborts the whole set.
///
/// `mic_calibrations` must be the same length as `input_channels` (use `None` for uncalibrated).
///
/// Before the take loop, `super::wake::wake_audio_chain` probes the chain
/// awake on the first input channel (bounded by
/// `super::wake::WAKE_BUDGET_SECS`).
///
/// `cancel` is a cooperative cancellation flag (see [`CancelFlag`]): when
/// set, the capture stops the streams and returns
/// `Err(CANCELLED_ERR)` ("cancelled") instead of analyzing.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
///
/// # Panics
/// Panics if the path or calibration counts differ from the input channel count.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
#[expect(
    clippy::too_many_lines,
    reason = "Keep the wake, repeated acquisition, and per-microphone analysis phases in order."
)]
pub fn record_and_analyze_with_multi_recorder(
    playback: &mut impl super::playback::SweepPlayback,
    recorder: &mut impl super::recorder::SweepRecorder,
    temp_wav_path: &Path,
    recorded_wav_paths: &[PathBuf],
    reference_signal: &[f32],
    sample_rate: u32,
    csv_paths: &[PathBuf],
    output_channel: u16,
    input_channels: &[u16],
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    mic_calibrations: &[Option<String>],
    sweep_range: Option<(f32, f32)>,
    num_sweeps: u16,
    cancel: Option<CancelFlag>,
) -> Result<Vec<CaptureAnalysis>, String> {
    use std::thread::sleep;
    use std::time::Duration;

    assert_eq!(input_channels.len(), recorded_wav_paths.len());
    assert_eq!(input_channels.len(), csv_paths.len());
    assert_eq!(input_channels.len(), mic_calibrations.len());

    let num_mics = input_channels.len();
    // See `record_and_analyze`: 2 takes have no outlier-rejection power.
    let num_sweeps = match num_sweeps.max(1) {
        1 => 1_usize,
        2 => {
            log::warn!(
                "[record_and_analyze_multi] num_sweeps=2 has no outlier rejection; using {MIN_REPEAT_SWEEPS}"
            );
            MIN_REPEAT_SWEEPS as usize
        }
        n => n as usize,
    };

    // Validate and load all microphone calibration files before opening audio
    // streams so bad files fail fast rather than after recording all sweeps.
    let compensations: Vec<Option<MicrophoneCompensation>> = mic_calibrations
        .iter()
        .map(|entry| {
            entry
                .as_deref()
                .map(|comp_path| MicrophoneCompensation::from_file(Path::new(comp_path)))
                .transpose()
        })
        .collect::<Result<_, _>>()?;

    // Wake the chain once on the first mic: streaming one channel proves
    // the input device is up for all of them.
    if let Some(&first_input) = input_channels.first() {
        super::wake::wake_audio_chain(
            playback,
            recorder,
            sample_rate,
            reference_signal
                .iter()
                .map(|sample| sample.abs())
                .fold(0.0_f32, f32::max),
            output_channel,
            first_input,
            output_device_name,
            input_device_name,
            cancel.as_ref(),
            Duration::from_secs_f64(super::wake::WAKE_BUDGET_SECS),
            "record_and_analyze_multi",
        )?;
    }

    // Take loop: one play/record cycle per take, all mics simultaneously.
    let mut takes_per_mic: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(num_sweeps); num_mics];
    let mut dropped_samples = 0_u64;
    let mut analysis_sample_rate = sample_rate;
    for take_index in 0..num_sweeps {
        if take_index > 0 {
            sleep(Duration::from_millis(INTER_TAKE_SETTLE_MS));
        }
        if num_sweeps > 1 {
            log::info!(
                "[record_and_analyze_multi] Sweep take {}/{}",
                take_index + 1,
                num_sweeps
            );
        }
        let take = capture_sweep_take_multi(
            playback,
            recorder,
            temp_wav_path,
            reference_signal,
            sample_rate,
            output_channel,
            input_channels,
            output_device_name,
            input_device_name,
            cancel.as_ref(),
        )
        .map_err(|error| {
            sweep_failure(
                &error,
                recorder,
                recorded_wav_paths.first().map(PathBuf::as_path),
                output_channel,
                output_device_name,
                reference_signal.len(),
                take_index,
            )
        })?;
        dropped_samples = dropped_samples.saturating_add(take.dropped_samples);
        // See `record_and_analyze`: guard against the device renegotiating
        // its sample rate mid-set (task-8 review A5).
        if take_index == 0 {
            analysis_sample_rate = take.analysis_sample_rate;
        } else if take.analysis_sample_rate != analysis_sample_rate {
            return Err(format!(
                "[record_and_analyze_multi] Input device renegotiated its sample rate \
                 mid-capture ({} Hz → {} Hz at take {}) — aborting the set; check the \
                 device connection",
                analysis_sample_rate,
                take.analysis_sample_rate,
                take_index + 1,
            ));
        }
        for (mic_i, recorded) in take.recorded_per_mic.into_iter().enumerate() {
            takes_per_mic[mic_i].push(recorded);
        }
    }

    // --- Analyze each mic channel independently ---
    let mut results = Vec::with_capacity(num_mics);
    for (mic_i, compensation) in compensations.iter().enumerate() {
        let lag_tag = format!("record_and_analyze_multi mic {mic_i}");
        results.push(analyze_sweep_takes(
            &recorded_wav_paths[mic_i],
            &csv_paths[mic_i],
            &takes_per_mic[mic_i],
            reference_signal,
            sample_rate,
            analysis_sample_rate,
            sweep_range,
            compensation.as_ref(),
            dropped_samples,
            &lag_tag,
            cancel.as_ref(),
        )?);
    }

    Ok(results)
}

/// Record and analyze capturing multiple input channels simultaneously.
///
/// Hardware equivalent of [`record_and_analyze_with_multi_recorder`] with a
/// [`super::recorder::CpalRecorder`]; emulated callers pass their own
/// [`super::recorder::SweepRecorder`] to the `_recorder` variant instead.
/// See [`record_and_analyze_with_multi_recorder`] for the take pipeline.
///
/// `cancel` is a cooperative cancellation flag (see [`CancelFlag`]): when
/// set, the capture stops the streams and returns
/// `Err(CANCELLED_ERR)` ("cancelled") instead of analyzing.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "capture-io")]
pub fn record_and_analyze_with_multi(
    playback: &mut impl super::playback::SweepPlayback,
    temp_wav_path: &Path,
    recorded_wav_paths: &[PathBuf],
    reference_signal: &[f32],
    sample_rate: u32,
    csv_paths: &[PathBuf],
    output_channel: u16,
    input_channels: &[u16],
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    mic_calibrations: &[Option<String>],
    sweep_range: Option<(f32, f32)>,
    num_sweeps: u16,
    cancel: Option<CancelFlag>,
) -> Result<Vec<CaptureAnalysis>, String> {
    let mut recorder = super::recorder::CpalRecorder::new("record_and_analyze_multi");
    record_and_analyze_with_multi_recorder(
        playback,
        &mut recorder,
        temp_wav_path,
        recorded_wav_paths,
        reference_signal,
        sample_rate,
        csv_paths,
        output_channel,
        input_channels,
        output_device_name,
        input_device_name,
        mic_calibrations,
        sweep_range,
        num_sweeps,
        cancel,
    )
}
