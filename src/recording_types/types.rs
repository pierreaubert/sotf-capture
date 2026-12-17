// Rust guideline compliant 2026-02-21

use serde::{Deserialize, Serialize};

/// Raw loopback WAV captured for a speaker/position take. This is separate
/// from visible mic recordings so the UI can keep ear mic rows clean while
/// still giving roomeq the loopback path required for raw-sweep CTC solving.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferMatrixLoopbackRecording {
    pub speaker_index: usize,
    pub mic_position_index: usize,
    pub wav_path: String,
}

/// State of a single channel's recording
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelRecordingState {
    /// Not yet recorded
    Empty,
    /// Currently recording
    Recording,
    /// Successfully recorded
    Done,
    /// Recording failed
    Error,
    /// Capture completed but the engine's per-take quality verdict is
    /// `trustworthy == false` (Task 9, review §4 item 1). The take result
    /// (including its [`TakeQualitySummary`]) is stored on the channel; the
    /// user must explicitly accept it (→ `Done`) or re-record (→ `Recording`).
    /// `ReviewNeeded` channels are NOT saved: every save path filters on
    /// `Done`.
    ReviewNeeded,
}

/// UI-facing summary of the engine's per-take quality verdict (Task 9).
///
/// Extracted from `crate::signal_recorder::CaptureAnalysis` by
/// [`crate::recording_helpers::summarize_take_quality`] and stored on
/// [`RecordingResult`] so the verdict survives from capture completion to
/// the point where the user reviews it. Canonical `RoomConfig` serialization
/// does not include this value; frontends persist it in the versioned
/// adjacent quality sidecar. `None` means quality was not measured or no
/// matching, current sidecar evidence was available — never infer a pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TakeQualitySummary {
    /// math-dsp verdict: false when any issue was raised (lag confidence,
    /// clipping, low coherence/SNR, severe drift advisory).
    pub trustworthy: bool,
    /// Quality score in [0, 1] from math-dsp.
    pub score: f32,
    /// Human-readable issues raised by the quality assessment (engine /
    /// math-dsp wording, English).
    pub issues: Vec<String>,
    /// Structured metric evidence and policy thresholds from the capture analysis.
    #[serde(default)]
    pub findings: Vec<crate::quality::QualityFinding>,
    /// Mean per-bin coherence across accepted takes (repeat captures with
    /// ≥ 4 accepted takes only).
    pub mean_coherence: Option<f32>,
    /// Median SNR (dB) against the pre-silence noise floor (repeat captures
    /// with a usable noise window only).
    pub median_snr_db: Option<f32>,
    /// Fraction of captured samples at full scale (clipping indicator).
    pub clip_fraction: f32,
    /// Estimated playback/capture clock drift in true ppm. `None` means the
    /// estimation was unavailable (low-confidence window) — this is NOT the
    /// same as 0 ppm and must never be rendered as "0 ppm" (Task-7 review
    /// carry-forward).
    pub drift_ppm: Option<f64>,
    /// True when the capture was time-rescaled for clock drift before
    /// analysis.
    pub drift_corrected: bool,
    /// Input samples dropped to ring-buffer overruns during the capture (R6).
    pub dropped_samples: u64,
    /// Takes accepted into the averaged measurement.
    pub accepted_count: usize,
    /// Takes rejected as outliers during repeat-sweep averaging.
    pub rejected_count: usize,
}

/// A saved microphone setup
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicrophonePreset {
    pub name: String,
    pub device_name: String,
    /// Physical input channels used
    pub channel_mappings: Vec<usize>,
    /// Calibration file per channel (parallel to `channel_mappings`)
    pub mic_calibration_paths: Vec<Option<String>>,
}

/// Persistent config for saved mic presets
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MicrophonePresetsConfig {
    pub presets: Vec<MicrophonePreset>,
}

/// Result of a single channel recording
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecordingResult {
    pub channel: usize,
    /// Sample rate of this take, independent of current device settings.
    /// Legacy and response-only imports may not supply a sample rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    pub wav_path: Option<String>,
    pub csv_path: Option<String>,
    pub frequencies: Vec<f32>,
    pub magnitude_db: Vec<f32>,
    pub phase_deg: Vec<f32>,
    // Advanced metrics
    pub impulse_response: Option<Vec<f32>>,
    pub impulse_time_ms: Option<Vec<f32>>,
    /// NaN denotes an unavailable bin; JSON encodes these gaps as null.
    #[serde(default, with = "sparse_series")]
    pub thd_percent: Option<Vec<f32>>,
    /// NaN denotes an unavailable bin; JSON encodes these gaps as null.
    #[serde(default, with = "sparse_nested_series")]
    pub harmonic_distortion_db: Option<Vec<Vec<f32>>>,
    /// Per-bin THD level in dB relative to fundamental (`10 log10(sum_k |Hk|^2 / |H1|^2)` over the available harmonic curves, §5.5).
    /// NaN denotes an unavailable bin; JSON encodes these gaps as null.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "sparse_series_f64"
    )]
    pub thd_db: Option<Vec<f64>>,
    /// Optional two-level compression probe delta in dB (`(L_85 - L_75) - 10.0 <= 0`, §5.5).
    /// NaN denotes an unavailable bin; JSON encodes these gaps as null.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "sparse_series_f64"
    )]
    pub compression_db: Option<Vec<f64>>,
    #[serde(default, with = "sparse_series")]
    pub excess_group_delay_ms: Option<Vec<f32>>,
    #[serde(default, with = "sparse_series")]
    pub rt60_ms: Option<Vec<f32>>,
    #[serde(default, with = "sparse_series")]
    pub clarity_c50_db: Option<Vec<f32>>,
    #[serde(default, with = "sparse_series")]
    pub clarity_c80_db: Option<Vec<f32>>,
    #[serde(default, with = "sparse_nested_series")]
    pub spectrogram_db: Option<Vec<Vec<f32>>>,
    /// Per-take quality verdict from the engine. `None` for results captured
    /// before quality gating, older sessions, or sessions without matching
    /// versioned sidecar evidence.
    #[serde(default)]
    pub quality: Option<TakeQualitySummary>,
    /// Exact signal settings used for this take. `None` for older recordings
    /// or imported measurements whose stimulus configuration is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stimulus_config: Option<crate::recording_helpers::EffectiveAcquisitionConfig>,
}

mod sparse_series {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "Serde's field serializer receives a reference to the complete Option field."
    )]
    pub fn serialize<S: Serializer>(
        series: &Option<Vec<f32>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        series
            .as_ref()
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.is_finite().then_some(*value))
                    .collect::<Vec<_>>()
            })
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<f32>>, D::Error> {
        Ok(
            Option::<Vec<Option<f32>>>::deserialize(deserializer)?.map(|values| {
                values
                    .into_iter()
                    .map(|value| value.unwrap_or(f32::NAN))
                    .collect()
            }),
        )
    }
}

mod sparse_series_f64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "Serde's field serializer receives a reference to the complete Option field."
    )]
    pub fn serialize<S: Serializer>(
        series: &Option<Vec<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        series
            .as_ref()
            .map(|values| {
                values
                    .iter()
                    .map(|value| value.is_finite().then_some(*value))
                    .collect::<Vec<_>>()
            })
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<f64>>, D::Error> {
        Ok(
            Option::<Vec<Option<f64>>>::deserialize(deserializer)?.map(|values| {
                values
                    .into_iter()
                    .map(|value| value.unwrap_or(f64::NAN))
                    .collect()
            }),
        )
    }
}

mod sparse_nested_series {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "Serde's field serializer receives a reference to the complete Option field."
    )]
    pub fn serialize<S: Serializer>(
        series: &Option<Vec<Vec<f32>>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        series
            .as_ref()
            .map(|curves| {
                curves
                    .iter()
                    .map(|values| {
                        values
                            .iter()
                            .map(|value| value.is_finite().then_some(*value))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<Vec<f32>>>, D::Error> {
        Ok(
            Option::<Vec<Vec<Option<f32>>>>::deserialize(deserializer)?.map(|curves| {
                curves
                    .into_iter()
                    .map(|values| {
                        values
                            .into_iter()
                            .map(|value| value.unwrap_or(f32::NAN))
                            .collect()
                    })
                    .collect()
            }),
        )
    }
}

impl RecordingResult {
    /// Whether the measured frequency response carries enough timing evidence
    /// to reconstruct an impulse without inventing phase or sample rate.
    #[must_use]
    pub fn can_reconstruct_impulse(&self) -> bool {
        self.sample_rate_hz.is_some_and(|rate| rate > 0)
            && self.frequencies.len() >= 2
            && self.magnitude_db.len() == self.frequencies.len()
            && self.phase_deg.len() == self.frequencies.len()
            && self
                .frequencies
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
            && self.frequencies.windows(2).all(|pair| pair[1] > pair[0])
            && self
                .magnitude_db
                .iter()
                .chain(&self.phase_deg)
                .all(|value| value.is_finite())
    }

    /// Measured impulse and its original millisecond axis, when valid.
    /// This evidence does not require guessing a legacy take's sample rate.
    #[must_use]
    pub fn measured_impulse(&self) -> Option<(&[f32], &[f32])> {
        let times = self.impulse_time_ms.as_deref()?;
        let impulse = self.impulse_response.as_deref()?;
        if times.is_empty()
            || times.len() != impulse.len()
            || times.iter().chain(impulse).any(|value| !value.is_finite())
            || times.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return None;
        }
        Some((times, impulse))
    }

    /// Compute `L_THD(f) = 10 log10(sum_k |Hk(f)|^2 / |H1(f)|^2)` in dB
    /// from Farina harmonic distortion curves or fallback `thd_percent`
    /// (§5.5).
    ///
    /// The curves in `harmonic_distortion_db` are ABSOLUTE levels
    /// (`20 log10 |Hk|`, as produced by math-dsp `compute_thd_from_ir`),
    /// so each bin must be divided by the fundamental power from
    /// `magnitude_db`; treating them as already-relative understates THD
    /// by exactly the fundamental level. Every available harmonic curve
    /// is summed, matching the producer's `thd_percent` definition
    /// (H2..H5), so both paths report the same metric.
    #[must_use]
    pub fn compute_thd_db_series(
        magnitude_db: &[f32],
        thd_percent: Option<&[f32]>,
        harmonic_distortion_db: Option<&[Vec<f32>]>,
    ) -> Option<Vec<f64>> {
        if let Some(harmonics) = harmonic_distortion_db
            && !harmonics.is_empty()
            && !harmonics[0].is_empty()
            && harmonics[0].len() == magnitude_db.len()
            && harmonics
                .iter()
                .all(|curve| curve.len() == harmonics[0].len())
        {
            let out: Vec<f64> = (0..harmonics[0].len())
                .map(|bin| {
                    // A missing fundamental or a bin with no measured
                    // harmonic is unknown, not a pristine -120 dB: -120 dB
                    // is a valid measurement (see the compression rule
                    // below), so gaps stay NaN like every sibling series.
                    let fundamental_db = magnitude_db[bin];
                    if !fundamental_db.is_finite() {
                        return f64::NAN;
                    }
                    let mut harmonic_power = 0.0_f64;
                    let mut measured = false;
                    for curve in harmonics {
                        let level_db = curve[bin];
                        if level_db.is_finite() {
                            harmonic_power += 10.0_f64.powf(f64::from(level_db) / 10.0);
                            measured = true;
                        }
                    }
                    if !measured {
                        return f64::NAN;
                    }
                    let fundamental_power = 10.0_f64.powf(f64::from(fundamental_db) / 10.0);
                    10.0 * (harmonic_power / fundamental_power).max(1e-12).log10()
                })
                .collect();
            return Some(out);
        }
        let pct = thd_percent?;
        // Mirror the harmonics path: a percent series that does not sit
        // on the fundamental's frequency grid cannot be zipped by bin.
        if pct.len() != magnitude_db.len() || pct.iter().all(|v| !(v.is_finite() && *v >= 0.0)) {
            return None;
        }
        Some(
            pct.iter()
                .map(|&v| {
                    if v.is_finite() && v >= 0.0 {
                        20.0 * (f64::from(v) / 100.0).max(1e-6).log10()
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
        )
    }

    /// Compute two-level large-signal compression probe delta in dB (§5.5):
    /// `Δ_comp(f) = min(0, (L_high(f) - L_low(f)) - nominal_step_db) <= 0`.
    #[must_use]
    pub fn compute_two_level_compression_db(
        low_level_spl_db: &[f32],
        high_level_spl_db: &[f32],
        nominal_step_db: f64,
    ) -> Option<Vec<f64>> {
        if low_level_spl_db.is_empty() || low_level_spl_db.len() != high_level_spl_db.len() {
            return None;
        }
        Some(
            low_level_spl_db
                .iter()
                .zip(high_level_spl_db.iter())
                .map(|(&l_lo, &l_hi)| {
                    if l_lo.is_finite() && l_hi.is_finite() {
                        ((f64::from(l_hi) - f64::from(l_lo)) - nominal_step_db).min(0.0)
                    } else {
                        // 0.0 dB is a valid result ("no compression"), so a
                        // missing bin must stay NaN, not masquerade as it.
                        f64::NAN
                    }
                })
                .collect(),
        )
    }
}
