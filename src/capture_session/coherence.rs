// Rust guideline compliant 2026-02-21

//! Welch magnitude-squared coherence between two recordings.
//!
//! Coherence backs Group-Delay optimization downstream: GD weights each bin
//! by how linearly the recorded take follows its reference. [`spectral_coherence`]
//! estimates γ²(f) = |Gxy|²/(Gxx·Gyy) from Hann-windowed, half-overlapping
//! segments. Delays short against the segment length preserve coherence, so
//! the pair needs no alignment (take/reference acoustic delays are ~1 ms
//! against ~1 s segments); bins without signal energy report 0, not NaN.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;
use std::f64::consts::PI;

/// Welch segment count for coherence estimation.
const COHERENCE_SEGMENTS: usize = 8;
/// Shortest usable Welch segment, in samples.
const MIN_SEGMENT_SAMPLES: usize = 256;

/// Estimate magnitude-squared coherence per nonnegative-frequency bin.
///
/// Returns `(frequency_hz, coherence)` pairs on the segment FFT grid.
/// Both inputs must share their length; acoustic-scale delays need no
/// alignment. Fails when the pair is empty, mismatched, or too short for
/// [`COHERENCE_SEGMENTS`] half-overlapping segments.
#[expect(
    clippy::cast_precision_loss,
    reason = "FFT bin indices and buffer lengths are converted to f64 for frequency coordinates."
)]
pub(super) fn spectral_coherence(
    recorded: &[f32],
    reference: &[f32],
    sample_rate_hz: u32,
) -> Result<Vec<(f64, f64)>, String> {
    if recorded.is_empty() || recorded.len() != reference.len() {
        return Err("coherence requires two nonempty recordings of equal length".into());
    }
    if sample_rate_hz == 0 {
        return Err("coherence requires a positive sample rate".into());
    }
    let segment_len = recorded.len() * 2 / (COHERENCE_SEGMENTS + 1);
    if segment_len < MIN_SEGMENT_SAMPLES {
        return Err("recording is too short for coherence estimation".into());
    }
    let step = segment_len / 2;
    let bins = segment_len / 2 + 1;
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(segment_len);
    let mut cross = vec![Complex64::default(); bins];
    let mut auto_recorded = vec![0.0; bins];
    let mut auto_reference = vec![0.0; bins];
    let mut windowed_x = vec![Complex64::default(); segment_len];
    let mut windowed_y = vec![Complex64::default(); segment_len];
    for index in 0..COHERENCE_SEGMENTS {
        let start = index * step;
        fill_windowed(&recorded[start..start + segment_len], &mut windowed_x);
        fill_windowed(&reference[start..start + segment_len], &mut windowed_y);
        fft.process(&mut windowed_x);
        fft.process(&mut windowed_y);
        for bin in 0..bins {
            cross[bin] += windowed_x[bin] * windowed_y[bin].conj();
            auto_recorded[bin] += windowed_x[bin].norm_sqr();
            auto_reference[bin] += windowed_y[bin].norm_sqr();
        }
    }
    let rate = f64::from(sample_rate_hz);
    Ok((0..bins)
        .map(|bin| {
            let denominator = auto_recorded[bin] * auto_reference[bin];
            let coherence = if denominator > 0.0 {
                (cross[bin].norm_sqr() / denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (bin as f64 * rate / segment_len as f64, coherence)
        })
        .collect())
}

/// Estimate single-sweep magnitude-squared coherence from a periodic
/// deconvolved impulse response by contrasting causal linear-IR energy against
/// non-causal noise and wrapped harmonic-distortion energy.
///
/// Welch MSC on a single logarithmic sweep is degenerate ($\gamma^2 \approx 1$
/// even under heavy noise) because each frequency occupies only one time
/// segment. In the periodic deconvolved IR of length $N$, the causal region
/// `[0..causal_len]` holds the linear room response plus noise while the
/// non-causal tail `[causal_len..N]` holds only deconvolved noise and wrapped
/// negative-lag Farina harmonics. Scaling the non-causal power spectrum by
/// `causal_len / noncausal_len` yields the Bendat–Piersol estimate
/// $\hat{\gamma}^2(f) = \max(P_{\text{causal}} - P_{\text{dist}}, 0) / P_{\text{causal}}$.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "FFT bin coordinates and smoothing widths use bounded f64/usize conversions."
)]
pub(super) fn deconvolved_ir_coherence(
    full_ir: &[f64],
    causal_len: usize,
    sample_rate_hz: u32,
    low_hz: f64,
    high_hz: f64,
) -> Result<Vec<(f64, f64)>, String> {
    if sample_rate_hz == 0 {
        return Err("coherence requires a positive sample rate".into());
    }
    if full_ir.len() < MIN_SEGMENT_SAMPLES || causal_len == 0 || causal_len >= full_ir.len() {
        return Err("deconvolved IR lacks separate causal and non-causal regions".into());
    }
    let noncausal_len = full_ir.len() - causal_len;
    if noncausal_len < MIN_SEGMENT_SAMPLES / 2 {
        return Err("non-causal IR tail is too short for coherence estimation".into());
    }
    let fft_len = full_ir.len();
    let bins = fft_len / 2 + 1;
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(fft_len);

    // Causal linear IR (zero-padded to fft_len) and non-causal noise/harmonics.
    let mut causal_buf = vec![Complex64::default(); fft_len];
    for (dst, &src) in causal_buf.iter_mut().zip(&full_ir[..causal_len]) {
        dst.re = src;
    }
    fft.process(&mut causal_buf);

    let mut noncausal_buf = vec![Complex64::default(); fft_len];
    for (dst, &src) in noncausal_buf
        .iter_mut()
        .skip(causal_len)
        .zip(&full_ir[causal_len..])
    {
        dst.re = src;
    }
    fft.process(&mut noncausal_buf);

    let length_ratio = causal_len as f64 / noncausal_len as f64;
    let mut p_causal = Vec::with_capacity(bins);
    let mut p_dist = Vec::with_capacity(bins);
    for bin in 0..bins {
        p_causal.push(causal_buf[bin].norm_sqr());
        p_dist.push(noncausal_buf[bin].norm_sqr() * length_ratio);
    }

    // Light local smoothing via prefix sums (half-width 3% of the bin
    // index, clamped to [4, 64] bins — a full width of about 1/12
    // octave where the clamp does not dominate) suppresses single-bin
    // Rayleigh variance without blurring narrow modes.
    let mut prefix_c = Vec::with_capacity(bins + 1);
    let mut prefix_d = Vec::with_capacity(bins + 1);
    prefix_c.push(0.0);
    prefix_d.push(0.0);
    for bin in 0..bins {
        prefix_c.push(prefix_c[bin] + p_causal[bin]);
        prefix_d.push(prefix_d[bin] + p_dist[bin]);
    }

    let bin_hz = f64::from(sample_rate_hz) / fft_len as f64;
    let start_bin = ((low_hz / bin_hz).ceil() as usize).clamp(1, bins.saturating_sub(1));
    let end_bin = ((high_hz / bin_hz).floor() as usize).min(bins.saturating_sub(1));
    if start_bin >= end_bin {
        return Err("calibrated sweep band has too few FFT bins for coherence".into());
    }
    // Keep the exported sidecar compact (~2048 rows max) while preserving
    // strictly increasing frequencies across [low_hz, high_hz].
    let span = end_bin - start_bin + 1;
    let stride = (span / 2048).max(1);
    let mut grid = Vec::with_capacity(span / stride + 2);
    let gamma_at = |bin: usize| {
        let half_width = ((bin as f64 * 0.03).round() as usize).clamp(4, 64);
        let lo = bin.saturating_sub(half_width).max(start_bin);
        let hi = (bin + half_width).min(end_bin);
        let c = prefix_c[hi + 1] - prefix_c[lo];
        let d = prefix_d[hi + 1] - prefix_d[lo];
        if c > 0.0 {
            ((c - d).max(0.0) / c).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let mut bin = start_bin;
    while bin <= end_bin {
        grid.push((bin as f64 * bin_hz, gamma_at(bin)));
        bin += stride;
    }
    // The stride steps from start_bin, so it lands on end_bin only when
    // the span divides evenly; force-emit the top bin (as the phase CSV
    // does) so the grid really spans [low_hz, high_hz].
    if grid
        .last()
        .is_some_and(|&(freq, _)| freq < end_bin as f64 * bin_hz)
    {
        grid.push((end_bin as f64 * bin_hz, gamma_at(end_bin)));
    }
    Ok(grid)
}

/// Copy samples into a Hann-windowed complex buffer of equal length.
#[expect(
    clippy::cast_precision_loss,
    reason = "Hann-window coefficients use floating-point sample positions over an allocated audio buffer."
)]
fn fill_windowed(samples: &[f32], windowed: &mut [Complex64]) {
    let last = (samples.len() - 1) as f64;
    for (n, sample) in samples.iter().enumerate() {
        let window = 0.5 - 0.5 * (2.0 * PI * n as f64 / last).cos();
        windowed[n] = Complex64::new(f64::from(*sample) * window, 0.0);
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Synthetic fixtures use bounded sample counts and intentionally quantized audio; exact comparisons verify unchanged settings and samples."
)]
mod tests {
    use super::*;

    /// Deterministic uniform noise in [-1, 1] for coherence fixtures.
    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as f64 / u64::MAX as f64) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn mean_coherence(grid: &[(f64, f64)]) -> f64 {
        grid.iter().map(|(_, gamma)| gamma).sum::<f64>() / grid.len() as f64
    }

    #[test]
    fn identical_signals_cohere_perfectly() {
        let signal = noise(48000, 7);
        let grid = spectral_coherence(&signal, &signal, 48000).unwrap();
        assert_eq!(grid.len(), 48000 * 2 / 9 / 2 + 1);
        assert!(grid.iter().all(|(_, gamma)| (gamma - 1.0).abs() < 1e-9));
        assert_eq!(grid[0].0, 0.0);
    }

    #[test]
    fn short_delay_preserves_coherence() {
        let reference = noise(48000, 11);
        let mut recorded = reference.clone();
        recorded.rotate_right(37);
        let grid = spectral_coherence(&recorded, &reference, 48000).unwrap();
        let mean = mean_coherence(&grid);
        assert!(mean > 0.999, "{mean}");
    }

    #[test]
    fn uncorrelated_noise_coheres_near_one_over_segments() {
        let grid = spectral_coherence(&noise(96000, 13), &noise(96000, 17), 48000).unwrap();
        let mean = mean_coherence(&grid);
        assert!(
            (0.02..0.30).contains(&mean),
            "uncorrelated mean coherence {mean} is outside the Welch expectation"
        );
    }

    #[test]
    fn added_noise_degrades_coherence_monotonically() {
        let reference = noise(96000, 19);
        let disturbance = noise(96000, 23);
        let mix = |amount: f32| -> Vec<f32> {
            reference
                .iter()
                .zip(&disturbance)
                .map(|(clean, dirt)| clean + amount * dirt)
                .collect()
        };
        let mild = mean_coherence(&spectral_coherence(&mix(0.25), &reference, 48000).unwrap());
        let heavy = mean_coherence(&spectral_coherence(&mix(1.0), &reference, 48000).unwrap());
        assert!(mild > 0.9, "{mild}");
        assert!(heavy > 0.4 && heavy < 0.65, "{heavy}");
    }

    #[test]
    fn silent_bins_report_zero_without_nan() {
        let zeros = vec![0.0; 48000];
        let grid = spectral_coherence(&zeros, &noise(48000, 29), 48000).unwrap();
        assert!(grid.iter().all(|(_, gamma)| *gamma == 0.0));
    }

    #[test]
    fn mismatched_or_short_pairs_are_refused() {
        assert!(spectral_coherence(&[], &[], 48000).is_err());
        assert!(spectral_coherence(&vec![0.1; 48000], &vec![0.1; 47999], 48000).is_err());
        assert!(spectral_coherence(&[0.1; 100], &[0.1; 100], 48000).is_err());
        assert!(spectral_coherence(&vec![0.1; 48000], &vec![0.1; 48000], 0).is_err());
    }

    #[test]
    fn deconvolved_grid_reaches_high_hz() {
        // The stride decimation steps from start_bin and used to stop
        // short of end_bin (86 bins / ~8 Hz short at these parameters),
        // despite claiming coverage across [low_hz, high_hz]; the phase
        // CSV force-emits its top bin and the grids disagreed.
        let mut ir = vec![0.0_f64; 524_288];
        ir[37] = 1.0;
        let grid = deconvolved_ir_coherence(&ir, 4_096, 48_000, 20.0, 20_000.0).unwrap();
        let bin_hz = 48_000.0_f64 / 524_288.0;
        let end_bin = (20_000.0 / bin_hz).floor();
        let last = grid.last().expect("grid nonempty").0;
        assert!(
            (last - end_bin * bin_hz).abs() <= bin_hz / 2.0,
            "last grid frequency {last} Hz, want {} Hz",
            end_bin * bin_hz
        );
    }

    #[test]
    fn deconvolved_ir_coherence_distinguishes_clean_noisy_and_uncorrelated() {
        let n = 16_384;
        let causal_len = 4_096;
        let mut clean = vec![0.0_f64; n];
        clean[37] = 1.0;
        let clean_grid =
            deconvolved_ir_coherence(&clean, causal_len, 48_000, 100.0, 10_000.0).unwrap();
        assert!(mean_coherence(&clean_grid) > 0.999);

        let raw_noise = noise(n, 42);
        let pure_noise: Vec<f64> = raw_noise.iter().map(|&x| f64::from(x) * 0.01).collect();
        let noise_grid =
            deconvolved_ir_coherence(&pure_noise, causal_len, 48_000, 100.0, 10_000.0).unwrap();
        assert!(
            mean_coherence(&noise_grid) < 0.25,
            "pure noise should yield low coherence, got {}",
            mean_coherence(&noise_grid)
        );
    }
}
