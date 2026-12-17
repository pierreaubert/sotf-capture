//! Start/end acoustic timing chirps around a source's logarithmic sweep.

use super::ValidatedCaptureSession;
use math_audio_dsp::signals::{apply_fade_in, apply_fade_out, try_gen_log_sweep};
use serde::{Deserialize, Serialize};

/// Exact stimulus-clock positions used for subsequent drift estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureStimulusLayout {
    /// Nominal stimulus clock in Hz.
    pub sample_rate_hz: u32,
    /// First sample of the start timing chirp.
    pub start_chirp_offset: usize,
    /// First sample of the end timing chirp.
    pub end_chirp_offset: usize,
    /// Length of either timing chirp in samples.
    pub chirp_samples: usize,
    /// First sample of the measurement sweep.
    pub sweep_offset: usize,
    /// Measurement sweep length, excluding silence and timing chirps.
    pub sweep_samples: usize,
    /// Complete stimulus length including quiet intervals.
    pub total_samples: usize,
}

/// Prepared stimulus and reference chirp for one source capture.
#[derive(Debug)]
pub struct CaptureStimulus {
    /// Mono playback waveform, bounded by the session amplitude.
    pub samples: Vec<f32>,
    /// Identical start/end reference chirp for acoustic delay estimation.
    pub timing_chirp: Vec<f32>,
    /// Positions on the stimulus clock, never assumed to be input offsets.
    pub layout: CaptureStimulusLayout,
}

/// Build the fixed acoustic timing protocol for a validated session.
///
/// Protocol v1 uses 100 ms 2–8 kHz chirps with 5 ms tapers, 500 ms
/// pre-silence/chirp-to-sweep silence/post-silence, and a two-second sweep
/// decay interval before the final chirp. The estimator must reject obscured
/// chirps in rooms whose decay exceeds that interval.
///
/// # Errors
/// Returns the waveform generator's error if sweep values cannot be represented.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Validated audio parameters feed the f32 waveform generator; the fixed fade rounds to whole frames."
)]
pub fn prepare_capture_stimulus(
    session: &ValidatedCaptureSession,
) -> Result<CaptureStimulus, String> {
    let plan = session.plan();
    let rate = plan.sample_rate_hz;
    let amplitude = plan.sweep.amplitude as f32;
    let mut chirp = try_gen_log_sweep(2000.0, 8000.0, amplitude, rate, 0.1)?;
    let mut sweep = match plan.sweep.bass_octave_duration_s {
        Some(bass) => math_audio_dsp::signals::gen_log_sweep_octave_scaled(
            plan.sweep.start_hz as f32,
            plan.sweep.end_hz as f32,
            amplitude,
            rate,
            bass,
            plan.sweep.duration_secs as f32,
        ),
        None => try_gen_log_sweep(
            plan.sweep.start_hz as f32,
            plan.sweep.end_hz as f32,
            amplitude,
            rate,
            plan.sweep.duration_secs as f32,
        )?,
    };
    if chirp.is_empty() || sweep.is_empty() {
        return Err("capture waveform generator returned an empty signal".into());
    }
    // Smooth on/off edges to avoid broadband clicks contaminating the timing fit.
    // Chirps start at 2 kHz so 5 ms spans 10 full cycles; the measurement sweep
    // starts at `plan.sweep.start_hz` (often 15-20 Hz), so scale its fade-in to
    // at least half a cycle at `start_hz` to prevent sub-cycle start clicks.
    let chirp_fade = (f64::from(rate) * 0.005).round() as usize;
    apply_fade_in(&mut chirp, chirp_fade);
    apply_fade_out(&mut chirp, chirp_fade);
    let sweep_fade_in_secs = (0.5 / plan.sweep.start_hz.max(1.0)).max(0.005);
    let sweep_fade_in =
        ((f64::from(rate) * sweep_fade_in_secs).round() as usize).min(sweep.len() / 8);
    let sweep_fade_out = chirp_fade.min(sweep.len() / 8);
    apply_fade_in(&mut sweep, sweep_fade_in);
    apply_fade_out(&mut sweep, sweep_fade_out);
    let quiet = rate as usize / 2;
    let start_chirp_offset = quiet;
    let sweep_offset = start_chirp_offset + chirp.len() + quiet;
    let end_chirp_offset = sweep_offset + sweep.len() + rate as usize * 2;
    let total_samples = end_chirp_offset + chirp.len() + quiet;
    let mut samples = vec![0.0; total_samples];
    samples[start_chirp_offset..start_chirp_offset + chirp.len()].copy_from_slice(&chirp);
    samples[sweep_offset..sweep_offset + sweep.len()].copy_from_slice(&sweep);
    samples[end_chirp_offset..end_chirp_offset + chirp.len()].copy_from_slice(&chirp);
    Ok(CaptureStimulus {
        samples,
        layout: CaptureStimulusLayout {
            sample_rate_hz: rate,
            start_chirp_offset,
            end_chirp_offset,
            chirp_samples: chirp.len(),
            sweep_offset,
            sweep_samples: sweep.len(),
            total_samples,
        },
        timing_chirp: chirp,
    })
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Synthetic fixtures use bounded sample counts and intentionally quantized audio; exact comparisons verify unchanged settings and samples."
)]
mod tests {
    use super::*;
    use crate::capture_session::CaptureSessionPlan;

    #[test]
    fn chirps_and_sweep_have_explicit_separate_positions_at_multiple_rates() {
        for rate in [44_100, 48_000, 96_000] {
            let mut plan: CaptureSessionPlan =
                serde_json::from_str(include_str!("../../tests/fixtures/capture-session.json"))
                    .unwrap();
            plan.sample_rate_hz = rate;
            let signal = prepare_capture_stimulus(&plan.validate().unwrap()).unwrap();
            let layout = signal.layout;
            assert_eq!(layout.start_chirp_offset, rate as usize / 2);
            assert_eq!(
                layout.end_chirp_offset - layout.sweep_offset - layout.sweep_samples,
                rate as usize * 2
            );
            assert_eq!(
                &signal.samples
                    [layout.start_chirp_offset..layout.start_chirp_offset + layout.chirp_samples],
                signal.timing_chirp.as_slice()
            );
            assert_eq!(
                &signal.samples
                    [layout.end_chirp_offset..layout.end_chirp_offset + layout.chirp_samples],
                signal.timing_chirp.as_slice()
            );
            assert!(
                signal.samples[..layout.start_chirp_offset]
                    .iter()
                    .all(|s| *s == 0.0)
            );
            assert!(
                signal
                    .samples
                    .iter()
                    .all(|s| s.is_finite() && s.abs() <= 0.1)
            );
            assert_eq!(signal.samples.len(), layout.total_samples);
        }
    }

    #[test]
    fn bass_weighting_extends_the_sweep_span_past_nominal() {
        use crate::capture_session::octave_weighted_sweep_seconds;

        let mut plan: CaptureSessionPlan =
            serde_json::from_str(include_str!("../../tests/fixtures/capture-session.json"))
                .unwrap();
        plan.sweep.duration_secs = 2.0;
        let unweighted = prepare_capture_stimulus(&plan.clone().validate().unwrap()).unwrap();
        plan.sweep.bass_octave_duration_s = Some(3.0);
        let weighted = prepare_capture_stimulus(&plan.clone().validate().unwrap()).unwrap();
        let expected = octave_weighted_sweep_seconds(20.0, 20000.0, Some(3.0), 2.0);
        assert!(expected > 2.0);
        let actual = weighted.layout.sweep_samples as f64 / f64::from(plan.sample_rate_hz);
        assert!((actual - expected).abs() < 2.0 / f64::from(plan.sample_rate_hz));
        assert!(weighted.layout.sweep_samples > unweighted.layout.sweep_samples);
        assert_eq!(
            weighted.layout.end_chirp_offset
                - weighted.layout.sweep_offset
                - weighted.layout.sweep_samples,
            plan.sample_rate_hz as usize * 2
        );
        assert_eq!(weighted.samples.len(), weighted.layout.total_samples);
    }

    #[test]
    fn bass_weighting_below_1hz_matches_generator_clamp() {
        use crate::capture_session::octave_weighted_sweep_seconds;

        // gen_log_sweep_octave_scaled clamps its start to >= 1 Hz, so the
        // 0.5-1 Hz octave is never swept. The duration predictor must use
        // the same clamped start or it overstates the span by exactly
        // bass * log2(1 / start) seconds.
        let mut plan: CaptureSessionPlan =
            serde_json::from_str(include_str!("../../tests/fixtures/capture-session.json"))
                .unwrap();
        plan.sweep.start_hz = 0.5;
        plan.sweep.duration_secs = 2.0;
        plan.sweep.bass_octave_duration_s = Some(3.0);
        let weighted = prepare_capture_stimulus(&plan.clone().validate().unwrap()).unwrap();
        let expected = octave_weighted_sweep_seconds(0.5, 20000.0, Some(3.0), 2.0);
        let actual = weighted.layout.sweep_samples as f64 / f64::from(plan.sample_rate_hz);
        assert!(
            (actual - expected).abs() < 2.0 / f64::from(plan.sample_rate_hz),
            "predicted {expected} s, generated {actual} s"
        );
    }
}
