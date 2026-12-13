use super::consts::DEFAULT_AUXILIARY_SIGNAL_LEVEL_DB;
use super::measurement::measurement_amplitude_from_level_db;
use super::misc::analyze_clipping;
use super::types::BassAnchorResults;
use super::types::CancelFlag;
use super::types::SplCalibrationResult;
use super::types::analyze_bass_anchor_recording;
use super::types::play_per_channel_and_record_mono;
use hound::{SampleFormat, WavSpec, WavWriter};
use math_audio_dsp::signals::gen_tone;

/// Run the bass-anchor capture across all output channels with
/// steady-state lock-in detection. See `run_bass_anchor_with_recording`
/// for the persisting variant.
///
/// # Arguments
/// * `channel_indices` - Output channel indices to probe (0-based)
/// * `channel_names`   - Human-readable name for each channel
/// * `sample_rate`     - Desired playback / capture sample rate in Hz
/// * `bass_freq_hz`    - Steady-state tone frequency in Hz
/// * `bass_duration_s` - Tone duration in seconds (≥ 2 · `fade_ms`)
/// * `fade_ms`         - Half-Hann fade-in / fade-out length in ms
/// * `num_windows`     - Sub-window count for circular-mean / std analysis
/// * `silence_duration_ms` - Silence gap between channels in ms
/// * `output_device_name`  - Playback device (None = default)
/// * `input_device_name`   - Recording device (None = default)
/// * `input_channel`       - Mic input channel index
/// * `loopback_input_channel` - Optional second input that captures the
///   raw playback signal. When `Some`, the per-channel reported phase
///   is `phase_mic − phase_loopback`, which cancels DAC delay / cpal
///   pre-roll / clock skew. Reusing `RecordingDeviceConfig.ctc_loopback_input_channel`
///   keeps the wiring identical to the CTC raw-sweep path.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
pub fn run_bass_anchor(
    channel_indices: &[u16],
    output_stream_width: Option<u16>,
    channel_names: &[String],
    sample_rate: u32,
    bass_freq_hz: f32,
    bass_duration_s: f32,
    fade_ms: f32,
    num_windows: u16,
    silence_duration_ms: f32,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    input_channel: u16,
    loopback_input_channel: Option<u16>,
    cancel: Option<CancelFlag>,
) -> Result<BassAnchorResults, String> {
    let (results, _recorded, _loopback, _input_sr) = run_bass_anchor_core(
        channel_indices,
        output_stream_width,
        channel_names,
        sample_rate,
        bass_freq_hz,
        bass_duration_s,
        fade_ms,
        num_windows,
        silence_duration_ms,
        output_device_name,
        input_device_name,
        input_channel,
        loopback_input_channel,
        DEFAULT_AUXILIARY_SIGNAL_LEVEL_DB,
        cancel.as_ref(),
        None,
    )?;
    Ok(results)
}

/// Run the bass-anchor capture and persist the raw mic recording.
///
/// Behaves like [`run_bass_anchor`] otherwise. When
/// `loopback_input_channel` is `Some`, the recording WAV is written as
/// a 2-channel f32 file (channel 0 = mic, channel 1 = loopback) so the
/// session can be re-analysed offline with
/// [`analyze_bass_anchor_recording`]; otherwise it is single-channel.
/// Transport failures save `capture-loss-*.json` beside the requested WAV;
/// rejected acquisitions do not publish a recording.
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Allocated recording lengths convert to f64 seconds for saved metadata."
)]
pub fn run_bass_anchor_with_recording(
    channel_indices: &[u16],
    output_stream_width: Option<u16>,
    channel_names: &[String],
    sample_rate: u32,
    bass_freq_hz: f32,
    bass_duration_s: f32,
    fade_ms: f32,
    num_windows: u16,
    silence_duration_ms: f32,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    input_channel: u16,
    loopback_input_channel: Option<u16>,
    recording_wav_path: &std::path::Path,
    signal_level_db: f32,
    cancel: Option<CancelFlag>,
) -> Result<BassAnchorResults, String> {
    let (results, recorded, loopback_recorded, input_sr) = run_bass_anchor_core(
        channel_indices,
        output_stream_width,
        channel_names,
        sample_rate,
        bass_freq_hz,
        bass_duration_s,
        fade_ms,
        num_windows,
        silence_duration_ms,
        output_device_name,
        input_device_name,
        input_channel,
        loopback_input_channel,
        signal_level_db,
        cancel.as_ref(),
        Some(super::continuity::recording_parent(recording_wav_path)),
    )?;

    let channels_out: u16 = if loopback_recorded.is_some() { 2 } else { 1 };
    let spec = WavSpec {
        channels: channels_out,
        sample_rate: input_sr,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(recording_wav_path, spec)
        .map_err(|e| format!("Failed to create bass-anchor recording WAV: {e}"))?;
    if let Some(ref lb) = loopback_recorded {
        if lb.len() != recorded.len() {
            crate::rate_limited_log!(
                warn,
                5,
                "[run_bass_anchor_with_recording] Mic/loopback length mismatch (mic={}, lb={}) — \
                 padding shorter side with zeros so the WAV stays interleaved. \
                 Live result is consistent; offline re-analysis of the WAV may report \
                 phase shifts in the padded region.",
                recorded.len(),
                lb.len()
            );
        }
        let n = recorded.len().max(lb.len());
        for i in 0..n {
            let mic_sample = recorded.get(i).copied().unwrap_or(0.0);
            let lb_sample = lb.get(i).copied().unwrap_or(0.0);
            writer
                .write_sample(mic_sample)
                .map_err(|e| format!("Failed to write bass-anchor mic sample: {e}"))?;
            writer
                .write_sample(lb_sample)
                .map_err(|e| format!("Failed to write bass-anchor loopback sample: {e}"))?;
        }
    } else {
        for &s in &recorded {
            writer
                .write_sample(s)
                .map_err(|e| format!("Failed to write bass-anchor sample: {e}"))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize bass-anchor WAV: {e}"))?;
    log::info!(
        "[run_bass_anchor_with_recording] Saved {} samples ({:.2}s, {}ch) to {}",
        recorded.len(),
        recorded.len() as f64 / f64::from(input_sr),
        channels_out,
        recording_wav_path.display()
    );
    Ok(results)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[expect(
    clippy::too_many_lines,
    reason = "Keep the validation, capture, and analysis sequence together."
)]
fn run_bass_anchor_core(
    channel_indices: &[u16],
    output_stream_width: Option<u16>,
    channel_names: &[String],
    sample_rate: u32,
    bass_freq_hz: f32,
    bass_duration_s: f32,
    fade_ms: f32,
    num_windows: u16,
    silence_duration_ms: f32,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    input_channel: u16,
    loopback_input_channel: Option<u16>,
    signal_level_db: f32,
    cancel: Option<&CancelFlag>,
    evidence_directory: Option<&std::path::Path>,
) -> Result<(BassAnchorResults, Vec<f32>, Option<Vec<f32>>, u32), String> {
    crate::limits::auxiliary_frames(
        sample_rate,
        channel_indices.len(),
        f64::from(bass_duration_s),
        f64::from(silence_duration_ms) / 1000.0,
    )?;
    if !bass_freq_hz.is_finite()
        || bass_freq_hz <= 0.0
        || f64::from(bass_freq_hz) >= f64::from(sample_rate) / 2.0
        || !fade_ms.is_finite()
        || fade_ms < 0.0
        || fade_ms * 2.0 > bass_duration_s * 1000.0
        || !signal_level_db.is_finite()
        || !(-60.0..=0.0).contains(&signal_level_db)
    {
        return Err("invalid bass-anchor frequency, fade, or level".into());
    }
    let num_channels = channel_indices.len();
    if num_channels == 0 {
        return Err("No channels for bass anchor".to_string());
    }
    if channel_names.len() != num_channels {
        return Err("channel_indices and channel_names must have the same length".to_string());
    }
    if bass_freq_hz <= 0.0 || bass_duration_s <= 0.0 || num_windows == 0 {
        return Err(format!(
            "Invalid bass-anchor params: freq={bass_freq_hz}, duration_s={bass_duration_s}, num_windows={num_windows}"
        ));
    }

    // Generate the steady-state tone at the playback sample rate.
    let amplitude = measurement_amplitude_from_level_db(signal_level_db);
    let tone = math_audio_dsp::signals::gen_steady_tone(
        bass_freq_hz,
        bass_duration_s,
        fade_ms,
        sample_rate,
        amplitude,
    );
    if tone.is_empty() {
        return Err(format!(
            "gen_steady_tone returned empty (freq={bass_freq_hz}, duration_s={bass_duration_s}, fade_ms={fade_ms})"
        ));
    }
    let tone_samples = tone.len();

    log::info!(
        "[run_bass_anchor] Generated {:.1} Hz × {:.2} s ({} samples, fade {:.0} ms, {} sub-windows) at {} Hz, level={:.1}dBFS{}",
        bass_freq_hz,
        bass_duration_s,
        tone_samples,
        fade_ms,
        num_windows,
        sample_rate,
        signal_level_db.min(0.0),
        if loopback_input_channel.is_some() {
            " + loopback ref"
        } else {
            ""
        }
    );

    // Play + record via the shared scaffolding.
    let capture = play_per_channel_and_record_mono(
        channel_indices,
        output_stream_width,
        sample_rate,
        &tone,
        silence_duration_ms,
        output_device_name,
        input_device_name,
        input_channel,
        loopback_input_channel,
        "run_bass_anchor",
        cancel,
        evidence_directory,
    )?;

    // Per-channel analysis via the pure helper.
    // `extract_tone_phase_windowed` operates at the recording's sample
    // rate directly, so no regeneration step is needed even when cpal
    // negotiates a different input rate.
    let results = analyze_bass_anchor_recording(
        &capture.recorded,
        capture.loopback_recorded.as_deref(),
        channel_names,
        channel_indices,
        capture.input_sr,
        bass_freq_hz,
        bass_duration_s,
        num_windows,
        &capture.analysis_offsets,
        capture.analysis_signal_samples,
    )?;

    for cr in &results.channels {
        log::info!(
            "[run_bass_anchor] {}: phase={:.2}°  mag={:.4}  stability={:.2}°{}{}",
            cr.channel_name,
            cr.bass_anchor_phase_deg,
            cr.bass_anchor_magnitude,
            cr.bass_anchor_stability_deg,
            cr.bass_anchor_loopback_phase_deg
                .map_or_default(|p| format!("  lb_phase={p:.2}°")),
            cr.bass_anchor_coherence
                .map_or_default(|c| format!("  γ²={c:.3}"))
        );
    }

    Ok((
        results,
        capture.recorded,
        capture.loopback_recorded,
        capture.input_sr,
    ))
}

/// Stable analysis window of an SPL calibration tone: skip 200 ms of
/// attack at `offset` and 200 ms of release at the tone end.
///
/// Any non-empty remainder is usable; requiring the remainder itself to
/// exceed one skirt (the old `end <= start + skirt` gate) silently raised
/// the minimum tone duration from the documented 0.4 s to 0.6 s and
/// rejected every validated duration in (0.3, 0.6] s.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "A positive fixed skirt rounds to whole frames."
)]
pub(super) fn spl_stable_window(
    offset: usize,
    signal_samples: usize,
    recorded_len: usize,
    input_sr: u32,
) -> Option<(usize, usize)> {
    let skirt = (0.2 * input_sr as f32) as usize;
    let start = offset.saturating_add(skirt);
    let end = offset
        .saturating_add(signal_samples)
        .saturating_sub(skirt)
        .min(recorded_len);
    (end > start).then_some((start, end))
}

/// Play a single-frequency sine wave through `output_channel` while
/// recording the mic. Returns the mic peak / RMS sample level over
/// the stable portion of the tone (skipping the first 200 ms of
/// attack and the last 200 ms of release).
///
/// # Errors
/// Returns an error for invalid settings, cancellation, device failures, or recording, analysis, calibration, or output failures.
#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "A positive fixed skirt rounds to whole frames; RMS and frequency use the f32 calibration API."
)]
pub fn run_spl_calibration(
    output_channel: u16,
    sample_rate: u32,
    reference_freq_hz: f32,
    amp: f32,
    duration_s: f32,
    output_device_name: Option<&str>,
    input_device_name: Option<&str>,
    input_channel: u16,
    cancel: Option<CancelFlag>,
) -> Result<SplCalibrationResult, String> {
    if !(8_000..=384_000).contains(&sample_rate)
        || !reference_freq_hz.is_finite()
        || reference_freq_hz <= 0.0
        || reference_freq_hz >= sample_rate as f32 / 2.0
    {
        return Err(format!(
            "Invalid SPL cal reference frequency: {reference_freq_hz}"
        ));
    }
    if !duration_s.is_finite() || duration_s <= 0.3 {
        return Err(format!(
            "SPL cal duration must be > 0.3 s, got {duration_s}"
        ));
    }
    if !amp.is_finite() || amp <= 0.0 || amp > 1.0 {
        return Err(format!("SPL cal amplitude must be in (0, 1], got {amp}"));
    }
    crate::limits::auxiliary_frames(sample_rate, 1, f64::from(duration_s), 0.2)?;

    // Apply short 20 ms fade-in/out tapers so the start/end don't click.
    // The 200 ms skirt on each end is ignored during analysis, so the
    // fades avoid hardware popping during attack/release without affecting
    // the measured level in the stable window.
    let mut tone = gen_tone(reference_freq_hz, amp, sample_rate, duration_s);
    if tone.is_empty() {
        return Err("gen_tone returned empty".to_string());
    }
    let fade_samples = ((f64::from(sample_rate) * 0.02).round() as usize).min(tone.len() / 4);
    math_audio_dsp::signals::apply_fade_in(&mut tone, fade_samples);
    math_audio_dsp::signals::apply_fade_out(&mut tone, fade_samples);

    log::info!(
        "[run_spl_calibration] Generated {:.0} Hz tone @ amp={:.3}, {:.1}s ({} samples)",
        reference_freq_hz,
        amp,
        duration_s,
        tone.len()
    );

    let capture = play_per_channel_and_record_mono(
        &[output_channel],
        None,
        sample_rate,
        &tone,
        // Short silence so the tone starts cleanly but the whole
        // capture finishes in a couple of seconds. The stability
        // window analysis below excludes the first 200 ms anyway.
        200.0,
        output_device_name,
        input_device_name,
        input_channel,
        None,
        "run_spl_calibration",
        cancel.as_ref(),
        None,
    )?;

    // Slice the mic recording to the stable portion of the tone.
    let Some((start, end)) = spl_stable_window(
        capture.analysis_offsets[0],
        capture.analysis_signal_samples,
        capture.recorded.len(),
        capture.input_sr,
    ) else {
        return Err(format!(
            "[run_spl_calibration] capture too short for stable-window analysis \
             (offset={}, signal_samples={}, recording={})",
            capture.analysis_offsets[0],
            capture.analysis_signal_samples,
            capture.recorded.len()
        ));
    };
    let stable = &capture.recorded[start..end];

    let peak = stable.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);

    // A clipped calibration tone silently corrupts spl_offset_db — refuse
    // instead of returning a plausible-looking but wrong level.
    let clip = analyze_clipping(stable);
    if clip.clipped_samples > 0 {
        return Err(format!(
            "[run_spl_calibration] Calibration tone clipped at the mic: {} samples at full scale \
             ({:.2}% of the stable window, peak {peak:.4}). Lower the output level or mic gain \
             and re-run the calibration.",
            clip.clipped_samples, clip.clip_percent,
        ));
    }

    let rms = {
        let sum_sq: f64 = stable.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        ((sum_sq / stable.len() as f64).sqrt()) as f32
    };

    log::info!(
        "[run_spl_calibration] Stable window [{start}..{end}) → peak={peak:.4}, rms={rms:.4}"
    );

    let result = SplCalibrationResult {
        sample_rate: capture.input_sr,
        peak_sample_level: peak,
        rms_sample_level: rms,
        reference_freq_hz,
        output_channel,
    };
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod spl_tests {
    use super::run_spl_calibration;

    #[test]
    fn extreme_duration_is_refused_before_tone_generation() {
        let error =
            run_spl_calibration(0, 48_000, 1_000.0, 0.25, 1e20, None, None, 0, None).unwrap_err();
        assert!(error.contains("bounded capture storage"), "{error}");
    }

    #[test]
    fn invalid_reference_is_refused_before_opening_devices() {
        for (rate, frequency, amplitude) in [
            (0, 1_000.0, 0.25),
            (48_000, 24_000.0, 0.25),
            (48_000, f32::NAN, 0.25),
            (48_000, 1_000.0, 0.0),
        ] {
            let error = run_spl_calibration(
                0,
                rate,
                frequency,
                amplitude,
                3.0,
                Some("invalid test output"),
                Some("invalid test input"),
                0,
                None,
            )
            .unwrap_err();
            assert!(
                error.contains("Invalid SPL cal") || error.contains("amplitude"),
                "{error}"
            );
        }
    }
}
