//! Per-take measurement-quality gate and clock-drift handling (R5).
//!
//! After a sweep take passes the capture gates (silence, clipping, cancel —
//! see `record.rs`), this module provides:
//!
//! - a hard **lag-lock gate** ([`check_lag_lock`]): if the cross-correlation
//!   between reference and capture has no confident peak, the take is
//!   refused instead of being analyzed at an arbitrary lag;
//! - **clock-drift decisions** ([`drift_action`]): split DAC/ADC clock setups
//!   (e.g. a USB mic against an interface output) accumulate lag over the
//!   sweep; large drift is corrected via
//!   `math_audio_dsp::analysis::correct_clock_drift`, very large drift
//!   additionally flags the take;
//! - the per-take quality report ([`build_capture_quality`]) carried back to
//!   callers inside [`CaptureAnalysis`].

// Rust guideline compliant 2026-02-21

use crate::quality::{
    QualityBand, QualityFinding, QualityMethod, QualityMetric, QualityPolicy, QualityStatus,
    QualityThreshold, QualityUnit, SINGLE_TAKE_SNR_THRESHOLD_DB, THD_WARNING_THRESHOLD_PERCENT,
    ThresholdComparison,
};
use math_audio_dsp::analysis::AnalysisResult;
use math_audio_dsp::analysis::ClockDriftEstimate;
use math_audio_dsp::analysis::MeasurementQualityReport;
use math_audio_dsp::analysis::{LagEstimate, MeasurementQualityConfig};

/// Outcome of one capture + analysis pass (`record_and_analyze`,
/// `record_and_analyze_multi`): the math-dsp analysis plus the engine-side
/// per-take quality verdict and capture diagnostics.
///
/// `AnalysisResult` is a math-dsp type and cannot carry these fields, so
/// they live in this wrapper. `quality` follows the math-dsp
/// `MeasurementQualityConfig::default()` thresholds. With a single-sweep
/// capture (`num_sweeps == 1`) coherence and the SNR metrics are not
/// populated and appear in `quality.missing_metrics` rather than as issues;
/// repeat captures (`num_sweeps > 1`) supply real coherence (when ≥ 4 takes
/// are accepted) and a measured-spectrum/noise-floor pair.
#[derive(Debug)]
pub struct CaptureAnalysis {
    /// Negotiated sample rate in Hz used for analysis and the saved capture WAV.
    pub analysis_sample_rate: u32,
    /// Frequency-response / distortion / decay analysis of the capture. For
    /// repeat captures this is the analysis of the drift-corrected,
    /// lag-aligned, synchronously averaged accepted takes (REW-style
    /// pre-deconvolution averaging).
    pub result: AnalysisResult,
    /// Per-take measurement-quality verdict (lag confidence, clipping,
    /// issues). `trustworthy == false` is advisory: the capture still
    /// succeeded; callers decide whether to confirm with the user.
    pub quality: MeasurementQualityReport,
    /// Structured capture evidence; unavailable estimates remain unknown.
    pub quality_findings: Vec<QualityFinding>,
    /// Estimated relative playback/capture clock drift, when the estimation
    /// itself succeeded *and* cleared the confidence bar (regardless of
    /// whether it was acted upon). Low-confidence correlator noise degrades
    /// to `None` via `usable_drift_estimate`. For repeat captures this is
    /// the first ACCEPTED take's estimate (all takes share the same clock
    /// pair; per-take estimates are logged).
    pub drift: Option<ClockDriftEstimate>,
    /// True when the capture was time-rescaled via `correct_clock_drift`
    /// before analysis (and before the WAV on disk was written). For repeat
    /// captures, true when ANY take was corrected.
    pub drift_corrected: bool,
    /// Input samples dropped because the capture ring buffer filled (R6),
    /// accumulated over all takes. For multi-mic captures this is the shared
    /// overrun counter, identical on every mic's report.
    pub dropped_samples: u64,
    /// Takes accepted into the final measurement (Task 8): 1 for a
    /// single-sweep capture, otherwise the number of takes that survived
    /// median/MAD outlier rejection during averaging. This is the truthful
    /// `num_sweeps` value callers should persist into
    /// `roomeq_model::RecordingConfiguration`.
    pub accepted_count: usize,
    /// Takes rejected as median/MAD outliers during repeat-sweep averaging
    /// (always 0 for single-sweep captures).
    pub rejected_count: usize,
}

/// Minimum drift-estimate confidence before drift is acted upon.
pub(super) const DRIFT_MIN_CONFIDENCE: f32 = 0.2;
/// |ppm| above which the capture is time-rescaled before analysis (drift
/// this large means split DAC/ADC clocks, e.g. a USB mic).
pub(super) const DRIFT_CORRECT_PPM: f64 = 20.0;
/// |ppm| above which the take additionally gets a quality issue: long
/// sweeps on split-clock setups smear HF phase even after correction.
pub(super) const DRIFT_SEVERE_PPM: f64 = 100.0;
/// |ppm| above which a drift estimate is physically implausible for an audio
/// clock (even a drifting USB clock stays within a few hundred ppm) and is
/// therefore treated as a garbage estimate: no correction is applied and the
/// take is flagged for review. Defense-in-depth only — the main protection
/// against garbage estimates is the correct-then-verify lock check in
/// `correct_take_clock_drift`.
pub(super) const DRIFT_IMPLAUSIBLE_PPM: f64 = 2000.0;

/// What to do about a measured clock drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DriftAction {
    /// No reliable drift estimate, or drift within tolerance.
    None,
    /// Correct the capture before analysis; log the measured ppm.
    Correct,
    /// Correct, and add an advisory quality issue to the take report.
    CorrectAndAdvise,
    /// Estimate is physically implausible (|ppm| > [`DRIFT_IMPLAUSIBLE_PPM`]):
    /// do NOT correct; flag the take for review instead.
    Implausible,
}

/// Trim leading/trailing padding (pre/post silence, fades) from a prepared
/// reference, leaving the active sweep.
///
/// Used to extend the noise-floor window through the reference's own
/// pre-silence and to isolate the sweep content of a take without padding
/// dilution. Mirrors math-dsp's internal `active_signal_span` threshold
/// (peak × 1e-6); falls back to the full slice when nothing exceeds the
/// threshold.
pub(super) fn active_reference_span(reference: &[f32]) -> &[f32] {
    let (start, end) = active_span_bounds(reference);
    &reference[start..end]
}

/// Start index of the active (non-padding) content in a prepared reference —
/// i.e. the length of its leading pre-silence/padding. Used to extend the
/// noise-floor window through the reference's own pre-silence (Task 8).
pub(super) fn active_reference_start(reference: &[f32]) -> usize {
    active_span_bounds(reference).0
}

fn active_span_bounds(reference: &[f32]) -> (usize, usize) {
    let peak = reference
        .iter()
        .filter(|sample| sample.is_finite())
        .map(|sample| sample.abs())
        .fold(0.0_f32, f32::max);
    if peak <= f32::EPSILON {
        return (0, reference.len());
    }
    let threshold = peak * 1e-6;
    let start = reference
        .iter()
        .position(|sample| sample.abs() > threshold)
        .unwrap_or(0);
    let end = reference
        .iter()
        .rposition(|sample| sample.abs() > threshold)
        .map_or(reference.len(), |index| index + 1);
    (start, end.max(start))
}

/// Decide whether a clock-drift estimate warrants correction / flagging.
/// Pure threshold logic, unit-tested without hardware. Drift alone never
/// fails a take.
pub(super) fn drift_action(drift: Option<&ClockDriftEstimate>) -> DriftAction {
    match drift {
        Some(estimate) if estimate.confidence >= DRIFT_MIN_CONFIDENCE => {
            let ppm = estimate.ppm.abs();
            if ppm > DRIFT_IMPLAUSIBLE_PPM {
                DriftAction::Implausible
            } else if ppm > DRIFT_SEVERE_PPM {
                DriftAction::CorrectAndAdvise
            } else if ppm > DRIFT_CORRECT_PPM {
                DriftAction::Correct
            } else {
                DriftAction::None
            }
        }
        _ => DriftAction::None,
    }
}

/// Drift estimate worth reporting downstream: estimation must have
/// succeeded *and* cleared [`DRIFT_MIN_CONFIDENCE`]. Below the bar the
/// number is correlator noise — a head-truncated take reads near −100%
/// (the sweep end locks at the sweep start) — so it degrades to `None`
/// and the verdict renders `drift n/a` instead of a scary impossible
/// value. Mirrors the gate inside [`drift_action`].
pub(super) fn usable_drift_estimate(
    drift: Option<ClockDriftEstimate>,
) -> Option<ClockDriftEstimate> {
    drift.filter(|estimate| {
        estimate.confidence.is_finite() && estimate.confidence >= DRIFT_MIN_CONFIDENCE
    })
}

/// Run `estimate_lag_with_confidence`, mapping estimation failure to the
/// same actionable advice as the confidence gate.
pub(super) fn estimate_lag_or_advise(
    reference: &[f32],
    recorded: &[f32],
    log_tag: &str,
) -> Result<LagEstimate, String> {
    math_audio_dsp::analysis::estimate_lag_with_confidence(reference, recorded).map_err(|e| {
        format!(
            "[{log_tag}] No reliable signal lock — check mic connection, \
             input channel, and playback level; background noise may be too high \
             (lag estimation failed: {e})"
        )
    })
}

/// Estimate sweep arrival with speaker/room coloration tolerance.
pub(super) fn estimate_sweep_lag_or_advise(
    reference: &[f32],
    recorded: &[f32],
    sample_rate: u32,
    log_tag: &str,
) -> Result<LagEstimate, String> {
    math_audio_dsp::analysis::estimate_sweep_lag_with_confidence(reference, recorded, sample_rate)
        .map_err(|error| format!("[{log_tag}] No reliable signal lock ({error}) — check mic connection and input routing for missing signal; inspect the saved take for incomplete sweep coverage or competing arrivals"))
}

/// Reject nonfinite or insufficient method-specific lag confidence.
///
/// The accepted estimate is passed into analysis rather than calculated again.
/// Wake probes retain generic correlation; acoustic sweeps use the weighted
/// envelope estimator and its validated minimum confidence.
pub(super) fn check_lag_lock(lag: &LagEstimate, log_tag: &str) -> Result<(), String> {
    let minimum = MeasurementQualityConfig::default().minimum_lag_confidence;
    if !lag.confidence.is_finite() || lag.confidence < minimum {
        return Err(format!(
            "[{log_tag}] No reliable signal lock (lag confidence {:.3} < {:.3}) — \
             check mic connection, input channel, and playback level; \
             background noise may be too high",
            lag.confidence, minimum,
        ));
    }
    Ok(())
}

/// Peak Farina harmonic-only THD (%) above which a sweep gets a warning.
/// Broadband residual noise is not included, so this is not THD+N.
/// The threshold warns when the deconvolved response may be nonlinear.
#[expect(
    clippy::cast_possible_truncation,
    reason = "The shared integer-valued threshold is exactly representable as f32."
)]
pub(super) const THD_WARN_PERCENT: f32 = THD_WARNING_THRESHOLD_PERCENT as f32;

/// Broadband SNR (dB) below which a single take gets a low-SNR quality
/// issue. Repeat captures get the finer spectral assessment from math-dsp
/// instead (`minimum_median_snr_db`, same 10 dB default); single takes
/// supply no measured/noise pair, so broadband RMS stands in.
#[expect(
    clippy::cast_possible_truncation,
    reason = "The shared integer-valued threshold is exactly representable as f32."
)]
pub(super) const SNR_WARN_DB: f32 = SINGLE_TAKE_SNR_THRESHOLD_DB as f32;

/// Bins whose fundamental sits more than this far below the response peak
/// are excluded from the THD verdict: where the room (or the excitation)
/// has a deep null, the Farina harmonic windows measure noise against a
/// near-zero fundamental and the ratio is meaningless.
const THD_FUNDAMENTAL_GATE_DB: f32 = 20.0;

/// Advisory issue when peak THD exceeds [`THD_WARN_PERCENT`], naming the
/// peak value and its frequency. Only bins whose fundamental is within
/// [`THD_FUNDAMENTAL_GATE_DB`] of the response peak count — THD at a deep
/// null or past the excited band is noise, not distortion. Returns `None`
/// for empty input, when no bin has a usable fundamental, or when every
/// counted bin is at/below the threshold. This estimates harmonic energy
/// from separated second through fifth harmonic impulse responses; it does
/// not include broadband noise. The three slices pair by index;
/// length mismatches shorten the comparison to the shared prefix.
pub(super) fn thd_warning_issue(
    frequencies: &[f32],
    thd_percent: &[f32],
    fundamental_db: &[f32],
    sweep_range: Option<(f32, f32)>,
) -> Option<String> {
    let (peak_freq, peak_thd) = thd_peak(frequencies, thd_percent, fundamental_db, sweep_range)?;
    if peak_thd > THD_WARN_PERCENT {
        Some(format!(
            "high distortion: peak THD {peak_thd:.1}% at {peak_freq:.0} Hz exceeds {THD_WARN_PERCENT:.0}% — lower the playback level and re-run"
        ))
    } else {
        None
    }
}

/// Control distortion in the speaker passband, excluding sweep endpoints.
/// Intersect with the stimulus range so unexcited frequencies never count.
fn thd_control_band(sweep_range: Option<(f32, f32)>) -> Option<(f32, f32)> {
    let (low, high) = sweep_range?;
    let low = low.max(80.0);
    let high = high.min(16_000.0);
    (low <= high).then_some((low, high))
}

fn thd_peak(
    frequencies: &[f32],
    thd_percent: &[f32],
    fundamental_db: &[f32],
    sweep_range: Option<(f32, f32)>,
) -> Option<(f32, f32)> {
    let (low_hz, high_hz) = thd_control_band(sweep_range)?;
    let peak_fundamental = frequencies
        .iter()
        .zip(fundamental_db)
        .filter(|(frequency, _)| **frequency >= low_hz && **frequency <= high_hz)
        .map(|(_, value)| *value)
        .filter(|value| value.is_finite())
        .max_by(f32::total_cmp)?;
    let floor = peak_fundamental - THD_FUNDAMENTAL_GATE_DB;
    let (peak_freq, peak_thd) = frequencies
        .iter()
        .zip(thd_percent.iter())
        .zip(fundamental_db.iter())
        .filter(|((frequency, _), _)| {
            frequency.is_finite() && **frequency >= low_hz && **frequency <= high_hz
        })
        .filter(|((_, thd), _)| thd.is_finite())
        .filter(|((_, _), fundamental)| **fundamental >= floor)
        .max_by(|((_, left), _), ((_, right), _)| left.total_cmp(right))
        .map(|((frequency, thd), _)| (*frequency, *thd))?;
    (peak_freq.is_finite() && peak_thd.is_finite()).then_some((peak_freq, peak_thd))
}

/// Advisory issue when the broadband SNR of a single take falls below
/// [`SNR_WARN_DB`]. `active` is the lag-aligned sweep content of the take
/// and `silence` its pre-sweep room-noise window; SNR is
/// 20·log10(RMS(active)/RMS(silence)). Returns `None` when either window
/// is empty, when either RMS is zero (digital silence means infinite SNR,
/// and a fully dead take never survives the lag gate), or when the SNR is
/// finite and at/above the threshold.
pub(super) fn snr_warning_issue(active: &[f32], silence: &[f32]) -> Option<String> {
    let snr_db = broadband_snr_db(active, silence)?;
    if snr_db < f64::from(SNR_WARN_DB) {
        Some(format!(
            "low SNR: broadband SNR {snr_db:.1} dB is below {SNR_WARN_DB:.1} dB — raise the playback level or reduce background noise"
        ))
    } else {
        None
    }
}

fn broadband_snr_db(active: &[f32], silence: &[f32]) -> Option<f64> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio-buffer sample counts normalize f64 power and fit within practical f64 integer precision."
    )]
    fn rms(samples: &[f32]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples
            .iter()
            .map(|&sample| f64::from(sample) * f64::from(sample))
            .sum();
        (sum / samples.len() as f64).sqrt()
    }
    let signal = rms(active);
    let noise = rms(silence);
    if signal.is_nan() || noise.is_nan() || signal <= 0.0 || noise <= 0.0 {
        return None;
    }
    let snr_db = 20.0 * (signal / noise).log10();
    snr_db.is_finite().then_some(snr_db)
}

/// Estimator inputs shared by the structured quality checks.
#[derive(Debug, Clone, Copy)]
pub(super) struct QualityAnalysis<'a> {
    pub recorded: &'a [f32],
    pub frequencies: &'a [f32],
    pub thd_percent: &'a [f32],
    pub harmonic_distortion_db: &'a [Vec<f32>],
    pub fundamental_db: &'a [f32],
    pub sweep_range: Option<(f32, f32)>,
    pub active: Option<&'a [f32]>,
    pub silence: Option<&'a [f32]>,
    pub single_take: bool,
}

/// Build typed findings using the same estimator inputs and thresholds as the legacy verdict.
#[expect(
    clippy::too_many_lines,
    reason = "The report lists each quality metric and its threshold in one place for auditing."
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Clipped-sample counts are converted to f64 only for quality reporting."
)]
pub(super) fn structured_quality_findings(analysis: QualityAnalysis<'_>) -> Vec<QualityFinding> {
    let QualityAnalysis {
        recorded,
        frequencies,
        thd_percent,
        harmonic_distortion_db,
        fundamental_db,
        sweep_range,
        active,
        silence,
        single_take,
    } = analysis;
    let mut findings = Vec::new();
    let clipped_samples = recorded
        .iter()
        .filter(|sample| sample.abs() >= super::misc::CLIP_THRESHOLD)
        .count();
    if clipped_samples > 0 {
        findings.push(QualityFinding {
            policy: QualityPolicy::SweepAnalysis,
            metric: QualityMetric::Clipping,
            status: QualityStatus::Warning,
            measured: Some(clipped_samples as f64),
            unit: QualityUnit::Count,
            band: None,
            method: QualityMethod::FullScaleSampleCount,
            threshold: Some(QualityThreshold {
                comparison: ThresholdComparison::EqualTo,
                value: 0.0,
            }),
            unknown_reason: None,
            recommendation: Some("reduce playback or input gain".into()),
            message: format!("{clipped_samples} captured samples reached full scale"),
        });
    }
    let band = thd_control_band(sweep_range).map(|(low_hz, high_hz)| QualityBand {
        low_hz: f64::from(low_hz),
        high_hz: f64::from(high_hz),
    });
    let thd_available = sweep_range.is_some()
        && harmonic_distortion_db.len() >= 4
        && harmonic_distortion_db
            .iter()
            .take(4)
            .all(|curve| curve.len() == frequencies.len() && curve.iter().all(|v| v.is_finite()))
        && harmonic_distortion_db
            .iter()
            .take(4)
            .any(|curve| curve.iter().any(|value| *value > -120.0));
    if !thd_available {
        let mut finding = QualityFinding::unknown_with_threshold(
            QualityPolicy::SweepAnalysis,
            QualityMetric::TotalHarmonicDistortion,
            QualityUnit::Percent,
            QualityMethod::FarinaHarmonicImpulseResponse,
            QualityThreshold {
                comparison: ThresholdComparison::AtMost,
                value: THD_WARNING_THRESHOLD_PERCENT,
            },
            "valid log-sweep harmonic impulse responses were not available",
            Some("use a valid swept-sine capture for harmonic distortion analysis".into()),
            "harmonic distortion is unavailable; no THD value was measured",
        );
        finding.band = band;
        findings.push(finding);
    } else if let Some((frequency, thd)) =
        thd_peak(frequencies, thd_percent, fundamental_db, sweep_range)
    {
        let pass = thd <= THD_WARN_PERCENT;
        findings.push(QualityFinding {
            policy: QualityPolicy::SweepAnalysis,
            metric: QualityMetric::TotalHarmonicDistortion,
            status: if pass { QualityStatus::Pass } else { QualityStatus::Warning },
            measured: Some(f64::from(thd)),
            unit: QualityUnit::Percent,
            band,
            method: QualityMethod::FarinaHarmonicImpulseResponse,
            threshold: Some(QualityThreshold {
                comparison: ThresholdComparison::AtMost,
                value: THD_WARNING_THRESHOLD_PERCENT,
            }),
            unknown_reason: None,
            recommendation: (!pass).then(|| "lower playback level and re-run".into()),
            message: format!(
                "peak harmonic distortion {thd:.1}% at {frequency:.0} Hz {} the {:.0}% advisory threshold",
                if pass { "meets" } else { "exceeds" }, THD_WARNING_THRESHOLD_PERCENT
            ),
        });
    } else {
        let mut finding = QualityFinding::unknown_with_threshold(
            QualityPolicy::SweepAnalysis,
            QualityMetric::TotalHarmonicDistortion,
            QualityUnit::Percent,
            QualityMethod::FarinaHarmonicImpulseResponse,
            QualityThreshold {
                comparison: ThresholdComparison::AtMost,
                value: THD_WARNING_THRESHOLD_PERCENT,
            },
            "no usable fundamental bins were available above the response gate",
            Some("check sweep level and response coverage, then repeat".into()),
            "harmonic distortion is unavailable in the usable response band",
        );
        finding.band = band;
        findings.push(finding);
    }

    if single_take {
        match active
            .zip(silence)
            .and_then(|(active, silence)| broadband_snr_db(active, silence))
        {
            Some(snr) => {
                let pass = snr >= SINGLE_TAKE_SNR_THRESHOLD_DB;
                findings.push(QualityFinding {
                    policy: QualityPolicy::SingleTake,
                    metric: QualityMetric::BroadbandSnr,
                    status: if pass {
                        QualityStatus::Pass
                    } else {
                        QualityStatus::Warning
                    },
                    measured: Some(snr),
                    unit: QualityUnit::Decibels,
                    band: None,
                    method: QualityMethod::BroadbandPowerRatio,
                    threshold: Some(QualityThreshold {
                        comparison: ThresholdComparison::AtLeast,
                        value: SINGLE_TAKE_SNR_THRESHOLD_DB,
                    }),
                    unknown_reason: None,
                    recommendation: (!pass)
                        .then(|| "raise playback level or reduce background noise".into()),
                    message: format!(
                        "single-take broadband SNR {snr:.1} dB {} the 10 dB advisory threshold",
                        if pass { "meets" } else { "is below" }
                    ),
                });
            }
            None => findings.push(QualityFinding::unknown_with_threshold(
                QualityPolicy::SingleTake,
                QualityMetric::BroadbandSnr,
                QualityUnit::Decibels,
                QualityMethod::BroadbandPowerRatio,
                QualityThreshold {
                    comparison: ThresholdComparison::AtLeast,
                    value: SINGLE_TAKE_SNR_THRESHOLD_DB,
                },
                "quiet or active signal window is unavailable, silent, or non-finite",
                Some("capture a quiet pre-sweep interval and a valid sweep".into()),
                "single-take broadband SNR is unavailable",
            )),
        }
    }
    findings
}

/// Build the per-take quality report.
///
/// Single-sweep captures pass `None` for all three spectral inputs (see
/// below), keeping the Task-7 semantics. Repeat captures supply the real
/// coherence from the robust average (only when non-empty — math-dsp treats
/// `Some([])` as the issue "coherence data was supplied but empty") and the
/// measured-spectrum / noise-floor pair on the shared deconvolution FFT
/// grid, making the report complete.
///
/// The SNR inputs are deliberately a pair: passing a noise floor without a
/// measured spectrum on the same grid (or vice versa, or with mismatched
/// lengths) makes math-dsp flag it as an issue, which would mark every such
/// take untrustworthy. A half-supplied or mismatched pair is therefore
/// dropped here (with a warning) instead of poisoning the verdict. With the
/// default config (`require_snr: false`, `require_coherence: false`) the
/// missing metrics are reported via `missing_metrics`, not as issues.
///
/// `extra_issues` (e.g. the severe-drift advisory) are appended and force
/// `trustworthy = false`, keeping the flag consistent with a non-empty
/// issue list.
pub(super) fn build_capture_quality(
    recorded: &[f32],
    lag: &LagEstimate,
    coherence: Option<&[f32]>,
    measured_spectrum_db: Option<&[f32]>,
    noise_floor_db: Option<&[f32]>,
    extra_issues: Vec<String>,
) -> MeasurementQualityReport {
    let coherence = coherence.filter(|values| !values.is_empty());
    let (measured_spectrum_db, noise_floor_db) = match (measured_spectrum_db, noise_floor_db) {
        (Some(measured), Some(noise)) if !measured.is_empty() && measured.len() == noise.len() => {
            (Some(measured), Some(noise))
        }
        (None, None) => (None, None),
        _ => {
            log::warn!(
                "[build_capture_quality] measured spectrum and noise floor must be supplied as a matched, equal-length pair — dropping both from the quality report"
            );
            (None, None)
        }
    };
    let mut report = math_audio_dsp::analysis::assess_measurement_quality(
        recorded,
        lag,
        coherence,
        measured_spectrum_db,
        noise_floor_db,
        MeasurementQualityConfig::default(),
    );
    if !extra_issues.is_empty() {
        report.issues.extend(extra_issues);
        report.trustworthy = false;
    }
    report
}

/// Peak-to-median block-RMS threshold (dB) above which non-causal energy in a
/// deconvolved sweep IR indicates an impulsive transient disturbance (door slam,
/// cough, mic bump, or buffer glitch) rather than stationary room noise
/// (Guski & Vorländer, *J. Acoust. Soc. Am.* 2014).
pub const IMPULSIVE_NOISE_PMR_WARN_DB: f64 = 12.0;

/// Minimum peak block RMS relative to the causal IR peak (dB) required before
/// flagging impulsive noise, preventing numerical roundoff in noiseless
/// synthetic captures from triggering false positives.
const IMPULSIVE_NOISE_FLOOR_REL_DB: f64 = -70.0;

/// Result of a Guski–Vorländer non-causal impulsive-noise check on a periodic
/// deconvolved sweep impulse response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpulsiveNoiseDetection {
    /// Ratio `20 * log10(max_block_rms / median_block_rms)` in dB across
    /// 20 ms blocks in the harmonic-free non-causal IR region.
    pub peak_to_median_db: f64,
    /// `true` when `peak_to_median_db` exceeds [`IMPULSIVE_NOISE_PMR_WARN_DB`]
    /// and the transient energy is above [`IMPULSIVE_NOISE_FLOOR_REL_DB`]
    /// relative to the causal IR peak.
    pub is_impulsive: bool,
}

/// Detect non-stationary impulsive noise (clicks, coughs, bumps, glitches)
/// during a swept-sine capture from its full periodic deconvolved IR.
///
/// Stationary background noise spreads uniformly across the non-causal region
/// `[causal_len .. harmonic_guard]`, yielding a low peak-to-median block-RMS
/// ratio (~2–5 dB). A transient impulse during the sweep deconvolves into a
/// localized burst in the non-causal region with a much higher peak-to-median
/// ratio. The trailing 15% of `full_ir` is excluded so negative-lag Farina
/// harmonic distortion impulses (`H2..H5`) are not mistaken for room impulses.
///
/// Returns `None` when `full_ir` lacks enough non-causal samples for at least
/// 4 analysis blocks or when the causal IR peak is zero.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Block sample counts are converted to f64 for RMS normalization."
)]
pub fn detect_impulsive_noise(
    full_ir: &[f64],
    causal_len: usize,
    sample_rate_hz: u32,
) -> Option<ImpulsiveNoiseDetection> {
    if sample_rate_hz == 0 || causal_len == 0 || causal_len >= full_ir.len() {
        return None;
    }
    let causal_peak = full_ir[..causal_len]
        .iter()
        .map(|s| s.abs())
        .fold(0.0_f64, f64::max);
    if !causal_peak.is_finite() || causal_peak <= 0.0 {
        return None;
    }
    // Exclude the trailing 15% where Farina negative-lag harmonics wrap.
    let harmonic_guard = (full_ir.len() * 85) / 100;
    if harmonic_guard <= causal_len {
        return None;
    }
    let region = &full_ir[causal_len..harmonic_guard];
    let block_len = ((sample_rate_hz as usize) / 50).max(64);
    if region.len() < block_len * 4 {
        return None;
    }
    let mut rms_blocks: Vec<f64> = region
        .chunks_exact(block_len)
        .map(|block| {
            let mean_sq = block.iter().map(|s| s * s).sum::<f64>() / block.len() as f64;
            mean_sq.sqrt()
        })
        .collect();
    let max_rms = rms_blocks.iter().copied().fold(0.0_f64, f64::max);
    if !max_rms.is_finite() || max_rms <= 0.0 {
        return Some(ImpulsiveNoiseDetection {
            peak_to_median_db: 0.0,
            is_impulsive: false,
        });
    }
    rms_blocks.sort_by(f64::total_cmp);
    // True median: for even block counts the upper middle element at
    // len/2 understates peak-to-median by 20*log10(upper/true) and can
    // flip the 12 dB verdict (Wolfram check 11).
    let mid = rms_blocks.len() / 2;
    let median_rms = if rms_blocks.len().is_multiple_of(2) && mid > 0 {
        f64::midpoint(rms_blocks[mid - 1], rms_blocks[mid])
    } else {
        rms_blocks[mid]
    };
    let rel_to_peak_db = 20.0 * (max_rms / causal_peak).log10();
    let peak_to_median_db = if median_rms > 1e-18 {
        20.0 * (max_rms / median_rms).log10()
    } else if rel_to_peak_db > IMPULSIVE_NOISE_FLOOR_REL_DB {
        60.0
    } else {
        0.0
    };
    let is_impulsive = peak_to_median_db > IMPULSIVE_NOISE_PMR_WARN_DB
        && rel_to_peak_db > IMPULSIVE_NOISE_FLOOR_REL_DB;
    Some(ImpulsiveNoiseDetection {
        peak_to_median_db,
        is_impulsive,
    })
}

/// Log the quality verdict for a take. Untrustworthy takes do not fail the
/// capture (the silence/clip/lag gates already hard-fail); they surface as a
/// warning until the UI confirmation flow lands (Task 9).
pub(super) fn log_capture_quality(report: &MeasurementQualityReport, log_tag: &str) {
    if report.trustworthy {
        log::info!(
            "[{log_tag}] Take quality: trustworthy (score {:.2}, lag confidence {:.3})",
            report.score,
            report.lag_confidence,
        );
    } else {
        log::warn!(
            "[{log_tag}] Take quality: NOT trustworthy (score {:.2}): {}",
            report.score,
            report.issues.join("; "),
        );
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Deterministic xorshift PRNG state maps u64 to [-1, 1] synthetic noise."
)]
mod impulsive_noise_tests {
    use super::*;

    #[test]
    fn clean_and_stationary_noise_irs_are_not_flagged_as_impulsive() {
        let mut clean = vec![0.0_f64; 65_536];
        clean[40] = 1.0;
        let clean_res = detect_impulsive_noise(&clean, 8_192, 48_000).unwrap();
        assert!(!clean_res.is_impulsive);

        // Stationary uniform white noise across the non-causal region.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut noisy = vec![0.0_f64; 65_536];
        noisy[40] = 1.0;
        for sample in &mut noisy[8_192..] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *sample = ((state as f64 / u64::MAX as f64) * 2.0 - 1.0) * 1e-3;
        }
        let noisy_res = detect_impulsive_noise(&noisy, 8_192, 48_000).unwrap();
        assert!(
            !noisy_res.is_impulsive,
            "stationary white noise should not trigger impulsive warning: {noisy_res:?}"
        );
    }

    #[test]
    fn peak_to_median_uses_the_true_median_for_even_block_counts() {
        // Exactly four 20 ms blocks with RMS {1,2,6,20} x 1e-3: the true
        // median is 4e-3 (PMR 13.98 dB, flagged), the upper median 6e-3
        // reports 10.46 dB and misses the 12 dB warn (Wolfram check 11).
        // Layout: causal_len 1000, guard at 85% of 5695 = 4840, so the
        // scored region is exactly 4 blocks of 960 samples at 48 kHz.
        let mut ir = vec![0.0_f64; 5_695];
        ir[40] = 1.0;
        for (block, rms) in [1e-3_f64, 2e-3, 6e-3, 20e-3].iter().enumerate() {
            for sample in &mut ir[1_000 + block * 960..1_000 + (block + 1) * 960] {
                *sample = *rms;
            }
        }
        let res = detect_impulsive_noise(&ir, 1_000, 48_000).unwrap();
        assert!(
            (res.peak_to_median_db - 13.979_400_087).abs() < 1e-6,
            "PMR {} dB",
            res.peak_to_median_db
        );
        assert!(res.is_impulsive, "{res:?}");
    }

    #[test]
    fn transient_burst_in_noncausal_region_triggers_impulsive_detection() {
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut ir = vec![0.0_f64; 65_536];
        ir[40] = 1.0;
        for sample in &mut ir[8_192..] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *sample = ((state as f64 / u64::MAX as f64) * 2.0 - 1.0) * 1e-3;
        }
        // Inject a localized 10 ms transient burst (~26 dB above the noise floor).
        for sample in &mut ir[20_000..20_480] {
            *sample += 0.03;
        }
        let res = detect_impulsive_noise(&ir, 8_192, 48_000).unwrap();
        assert!(
            res.is_impulsive && res.peak_to_median_db > IMPULSIVE_NOISE_PMR_WARN_DB,
            "transient burst must be detected as impulsive noise: {res:?}"
        );
    }
}
