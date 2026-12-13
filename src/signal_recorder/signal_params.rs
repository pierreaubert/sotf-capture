use super::signal_type::SignalType;
use super::types::SignalParams;
use math_audio_dsp::signals::STI_MIN_SAMPLE_RATE_HZ;

/// Build `SignalParams` for the sweep path used by `record_and_analyze`.
///
/// When `RecordingConfiguration` carries the GD-Opt v2 fields, returns an
/// [`SignalParams::OctaveSweep`]; otherwise falls back to legacy
/// [`SignalParams::Sweep`] so existing callers are not affected.
#[must_use]
pub fn sweep_params_from_config(
    start_freq: f32,
    end_freq: f32,
    amp: f32,
    bass_octave_duration_s: Option<f32>,
    pre_silence_s: Option<f32>,
    post_silence_s: Option<f32>,
) -> SignalParams {
    match bass_octave_duration_s {
        Some(bass_dur) => SignalParams::OctaveSweep {
            start_freq,
            end_freq,
            amp,
            bass_octave_duration_s: bass_dur.clamp(1.0, 10.0),
            pre_silence_s: pre_silence_s.unwrap_or(2.0).max(0.0),
            post_silence_s: post_silence_s.unwrap_or(2.0).max(0.0),
        },
        None => SignalParams::Sweep {
            start_freq,
            end_freq,
            amp,
        },
    }
}

/// Validate signal parameters
///
/// # Errors
/// Returns an error if the rate, duration, frequencies, levels, or signal-specific parameters are invalid.
#[expect(
    clippy::too_many_lines,
    reason = "Keep the related validation rules together before any audio acquisition can begin."
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Nyquist is represented in f32 to match the public f32 signal-frequency parameters."
)]
pub fn validate_signal_params(
    signal_type: SignalType,
    params: &SignalParams,
    duration: f32,
    sample_rate: u32,
) -> Result<(), String> {
    if sample_rate == 0 {
        return Err("Sample rate must be positive".to_string());
    }
    // Finiteness is checked explicitly everywhere below: every ordered
    // comparison against NaN is false, so `x <= 0.0 || x >= nyquist`
    // style range checks silently accept NaN, and an infinite duration
    // saturates to usize::MAX frames downstream.
    if signal_type != SignalType::Mls && !(duration.is_finite() && duration > 0.0) {
        return Err("Duration must be positive".to_string());
    }

    let nyquist = sample_rate as f32 / 2.0;
    let freq_ok = |freq: &f32| freq.is_finite() && *freq > 0.0 && *freq < nyquist;
    let amp_ok = |amp: &f32| amp.is_finite() && *amp > 0.0 && *amp <= 1.0;

    match (signal_type, params) {
        (SignalType::Tone, SignalParams::Tone { freq, amp }) => {
            if !freq_ok(freq) {
                return Err(format!(
                    "Tone frequency {freq} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if !amp_ok(amp) {
                return Err(format!("Amplitude {amp} must be in range (0, 1]"));
            }
        }
        (
            SignalType::TwoTone,
            SignalParams::TwoTone {
                freq1,
                amp1,
                freq2,
                amp2,
            },
        ) => {
            if !freq_ok(freq1) {
                return Err(format!(
                    "First frequency {freq1} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if !freq_ok(freq2) {
                return Err(format!(
                    "Second frequency {freq2} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if !amp_ok(amp1) {
                return Err(format!("First amplitude {amp1} must be in range (0, 1]"));
            }
            if !amp_ok(amp2) {
                return Err(format!("Second amplitude {amp2} must be in range (0, 1]"));
            }
        }
        (
            SignalType::Sweep | SignalType::SynchronizedSweep,
            SignalParams::Sweep {
                start_freq,
                end_freq,
                amp,
            }
            | SignalParams::SynchronizedSweep {
                start_freq,
                end_freq,
                amp,
            },
        ) => {
            if !freq_ok(start_freq) {
                return Err(format!(
                    "Start frequency {start_freq} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if !freq_ok(end_freq) {
                return Err(format!(
                    "End frequency {end_freq} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if *start_freq >= *end_freq {
                return Err(format!(
                    "Start frequency {start_freq} Hz must be less than end frequency {end_freq} Hz"
                ));
            }
            if !amp_ok(amp) {
                return Err(format!("Amplitude {amp} must be in range (0, 1]"));
            }
        }
        (
            SignalType::Sweep,
            SignalParams::OctaveSweep {
                start_freq,
                end_freq,
                amp,
                bass_octave_duration_s,
                pre_silence_s,
                post_silence_s,
            },
        ) => {
            // Mirror the `Sweep` arm: the octave-scaled variant is the
            // UI-default sweep, so it must not skip Nyquist / ordering /
            // amplitude validation (the math-dsp generator does not clamp
            // to Nyquist either). The octave timing fields size the
            // generated buffers, so they need the same finiteness checks.
            if !freq_ok(start_freq) {
                return Err(format!(
                    "Start frequency {start_freq} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if !freq_ok(end_freq) {
                return Err(format!(
                    "End frequency {end_freq} Hz must be in range (0, {nyquist} Hz)"
                ));
            }
            if *start_freq >= *end_freq {
                return Err(format!(
                    "Start frequency {start_freq} Hz must be less than end frequency {end_freq} Hz"
                ));
            }
            if !amp_ok(amp) {
                return Err(format!("Amplitude {amp} must be in range (0, 1]"));
            }
            if !(bass_octave_duration_s.is_finite() && *bass_octave_duration_s > 0.0) {
                return Err(format!(
                    "Bass octave duration {bass_octave_duration_s} s must be positive and finite"
                ));
            }
            if !(pre_silence_s.is_finite() && *pre_silence_s >= 0.0) {
                return Err(format!(
                    "Pre-silence {pre_silence_s} s must be non-negative and finite"
                ));
            }
            if !(post_silence_s.is_finite() && *post_silence_s >= 0.0) {
                return Err(format!(
                    "Post-silence {post_silence_s} s must be non-negative and finite"
                ));
            }
        }
        (_, SignalParams::Noise { amp }) | (SignalType::Dirac, SignalParams::Dirac { amp })
            if !amp_ok(amp) =>
        {
            return Err(format!("Amplitude {amp} must be in range (0, 1]"));
        }
        (SignalType::Mls, SignalParams::Mls { order, amp }) => {
            if !(2..=24).contains(order) {
                return Err(format!("MLS order {order} must be in range [2, 24]"));
            }
            if !amp_ok(amp) {
                return Err(format!("Amplitude {amp} must be in range (0, 1]"));
            }
        }
        (SignalType::Stipa, SignalParams::Stipa) if sample_rate < STI_MIN_SAMPLE_RATE_HZ => {
            return Err(format!(
                "STIPA requires a sample rate of at least {STI_MIN_SAMPLE_RATE_HZ} Hz, got {sample_rate}"
            ));
        }
        _ => {}
    }

    Ok(())
}
