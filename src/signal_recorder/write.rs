use hound::{SampleFormat, WavSpec, WavWriter};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use tempfile::NamedTempFile;

#[cfg(feature = "capture-io")]
pub(super) fn write_selected_channel_to_ring<T: cpal::Sample>(
    producer: &mut rtrb::Producer<f32>,
    data: &[T],
    channels: usize,
    channel_idx: usize,
) -> usize
where
    f32: cpal::FromSample<T>,
{
    if channels == 0 || channel_idx >= channels {
        return 0;
    }

    let frames = data.len() / channels;
    let writable = producer.slots().min(frames);
    if writable == 0 {
        return 0;
    }
    let Ok(mut chunk) = producer.write_chunk_uninit(writable) else {
        return 0;
    };
    let (first, second) = chunk.as_mut_slices();
    for (frame_idx, slot) in first.iter_mut().chain(second.iter_mut()).enumerate() {
        let sample = <f32 as cpal::FromSample<T>>::from_sample_(data[frame_idx * channels + channel_idx]);
        slot.write(sample);
    }
    // SAFETY: Every slot in `0..writable` was initialized above.
    unsafe { chunk.commit(writable) };
    writable
}

#[cfg(feature = "capture-io")]
pub(super) fn write_capture_pairs_to_ring<T>(
    producer: &mut rtrb::Producer<(f32, f32)>,
    data: &[T],
    channels: usize,
    input_idx: usize,
    loopback_idx: Option<usize>,
) -> usize
where
    T: cpal::Sample,
    f32: cpal::FromSample<T>,
{
    use cpal::Sample;

    if channels == 0 || input_idx >= channels || loopback_idx.is_some_and(|idx| idx >= channels) {
        return 0;
    }

    let frames = data.len() / channels;
    let writable = producer.slots().min(frames);
    if writable == 0 {
        return 0;
    }

    let Ok(mut chunk) = producer.write_chunk_uninit(writable) else {
        return 0;
    };

    let (first, second) = chunk.as_mut_slices();
    for (frame_idx, slot) in first.iter_mut().chain(second.iter_mut()).enumerate() {
        let base = frame_idx * channels;
        let mic_sample = f32::from_sample(data[base + input_idx]);
        let loopback_sample = loopback_idx.map_or(0.0, |idx| f32::from_sample(data[base + idx]));
        slot.write((mic_sample, loopback_sample));
    }
    unsafe { chunk.commit(writable) };
    writable
}

/// Write signal to a temporary WAV file
///
/// # Errors
/// Returns an error if the temporary file cannot be created or its WAV data cannot be written.
pub fn write_temp_wav(
    signal: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<NamedTempFile, String> {
    let temp_file = NamedTempFile::with_suffix(".wav")
        .map_err(|e| format!("Failed to create temp file: {e}"))?;

    write_wav_file(temp_file.path(), signal, sample_rate, channels)?;

    Ok(temp_file)
}

/// Write signal to a WAV file
///
/// # Errors
/// Returns an error if the WAV file cannot be created, written, or finalized.
pub fn write_wav_file(
    path: &Path,
    signal: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<(), String> {
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };

    let mut writer =
        WavWriter::create(path, spec).map_err(|e| format!("Failed to create WAV writer: {e}"))?;

    for &sample in signal {
        writer
            .write_sample(sample)
            .map_err(|e| format!("Failed to write sample: {e}"))?;
    }

    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize WAV file: {e}"))?;

    Ok(())
}

/// Log-frequency interpolation of a curve sampled on `source_freqs_hz`
/// (ascending, e.g. a linear FFT bin grid) onto `target_freqs_hz` (e.g. the
/// log-spaced analysis CSV grid).
///
/// Targets outside the source range clamp to the nearest endpoint value. A
/// bracket spanning a DC (0 Hz) source bin has no log coordinate and falls
/// back to the upper sample. Empty sources yield zeros.
#[must_use]
pub fn interpolate_log_frequency_grid(
    source_freqs_hz: &[f32],
    source_values: &[f32],
    target_freqs_hz: &[f32],
) -> Vec<f32> {
    let n = source_freqs_hz.len().min(source_values.len());
    if n == 0 {
        return vec![0.0; target_freqs_hz.len()];
    }
    let source_freqs = &source_freqs_hz[..n];
    let source_values = &source_values[..n];

    target_freqs_hz
        .iter()
        .map(|&target| {
            if !target.is_finite() || target <= source_freqs[0] {
                return source_values[0];
            }
            if target >= source_freqs[n - 1] {
                return source_values[n - 1];
            }
            // Ascending grid: first index strictly above the target.
            let upper = source_freqs.partition_point(|&f| f <= target);
            let lower = upper - 1;
            let (f_lo, f_hi) = (source_freqs[lower], source_freqs[upper]);
            let (v_lo, v_hi) = (source_values[lower], source_values[upper]);
            if f_lo <= 0.0 || f_hi <= f_lo {
                return v_hi;
            }
            let t = (target.ln() - f_lo.ln()) / (f_hi.ln() - f_lo.ln());
            v_lo + t * (v_hi - v_lo)
        })
        .collect()
}

/// Write an [`math_audio_dsp::analysis::AnalysisResult`] to CSV with the exact
/// column layout of math-dsp's `write_analysis_csv`, plus optional
/// `coherence` (γ²) and `noise_floor_db` columns appended last (B2).
///
/// Column order matters: math-dsp's `read_analysis_csv` parses columns ≥ 8
/// POSITIONALLY, so the original eight columns stay first and the new ones
/// are appended; autoeq's `load_driver_measurement` is header-name driven
/// and picks `coherence` / `noise_floor_db` up by name regardless of order.
/// math-dsp's own writer does not support extra columns and must not be
/// modified (it lives in the sibling math-audio repo), hence this wrapper.
///
/// `coherence` / `noise_floor_db`, when `Some`, must already be sampled on
/// `result.frequencies` (use [`interpolate_log_frequency_grid`] for FFT-grid
/// data). A `None` column is omitted from header and rows entirely rather
/// than fabricated — an all-ones coherence column would be a lie (B1-class)
/// and autoeq's gate degrades honestly when the column is missing.
///
/// # Errors
/// Returns an error if the destination cannot be created or the CSV cannot be written or flushed.
pub fn write_analysis_csv_extended(
    result: &math_audio_dsp::analysis::AnalysisResult,
    output_path: &Path,
    compensation: Option<&math_audio_dsp::analysis::MicrophoneCompensation>,
    coherence: Option<&[f32]>,
    noise_floor_db: Option<&[f32]>,
) -> Result<(), String> {
    for (name, column) in [("coherence", coherence), ("noise_floor_db", noise_floor_db)] {
        if let Some(values) = column
            && values.len() != result.frequencies.len()
        {
            return Err(format!(
                "write_analysis_csv_extended: {name} column has {} values for {} CSV rows",
                values.len(),
                result.frequencies.len()
            ));
        }
    }
    if result.frequencies.is_empty() {
        return Err("Cannot write CSV: Analysis result has no frequency points!".to_string());
    }

    let file = std::fs::File::create(output_path)
        .map_err(|e| format!("Failed to create CSV file: {e}"))?;
    let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);

    // The first eight columns mirror math-dsp's write_analysis_csv exactly.
    writer
        .write_all(b"frequency_hz,spl_db,phase_deg,thd_percent,rt60_ms,c50_db,c80_db,group_delay_ms")
        .map_err(|e| format!("Failed to write header: {e}"))?;
    if coherence.is_some() {
        writer
            .write_all(b",coherence")
            .map_err(|e| format!("Failed to write header: {e}"))?;
    }
    if noise_floor_db.is_some() {
        writer
            .write_all(b",noise_floor_db")
            .map_err(|e| format!("Failed to write header: {e}"))?;
    }
    writer
        .write_all(b"\n")
        .map_err(|e| format!("Failed to write header: {e}"))?;

    let mut row = String::with_capacity(128);
    for i in 0..result.frequencies.len() {
        let freq = result.frequencies[i];
        let mut spl = result.spl_db[i];
        // Same inverse-compensation semantics as math-dsp's writer: subtract
        // the microphone's deviation to recover the true SPL.
        if let Some(comp) = compensation {
            spl -= comp.interpolate_at(freq);
        }
        let phase = result.phase_deg[i];
        // An absent or short THD vector means that distortion was not
        // measured at this frequency. Write an explicit NaN marker instead
        // of fabricating a clean 0% result; the shared CSV reader accepts
        // it and downstream finite-value checks can keep it unavailable.
        row.clear();
        let _ = write!(row, "{freq:.6},{spl:.3},{phase:.6}");
        for (series, decimals) in [
            (result.thd_percent.as_slice(), 6usize),
            (result.rt60_ms.as_slice(), 3),
            (result.clarity_c50_db.as_slice(), 3),
            (result.clarity_c80_db.as_slice(), 3),
            (result.excess_group_delay_ms.as_slice(), 6),
        ] {
            match series.get(i).copied().filter(|v| v.is_finite()) {
                Some(value) => {
                    let _ = write!(row, ",{value:.decimals$}");
                }
                None => row.push_str(",NaN"),
            }
        }
        if let Some(values) = coherence {
            let _ = write!(row, ",{:.4}", values[i]);
        }
        if let Some(values) = noise_floor_db {
            let _ = write!(row, ",{:.3}", values[i]);
        }
        row.push('\n');
        writer
            .write_all(row.as_bytes())
            .map_err(|e| format!("Failed to write data: {e}"))?;
    }
    writer
        .flush()
        .map_err(|e| format!("Failed to flush CSV file: {e}"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::write_analysis_csv_extended;
    use math_audio_dsp::analysis::AnalysisResult;

    #[test]
    fn csv_marks_unavailable_thd_nan_and_preserves_measured_values() {
        let mut result = AnalysisResult {
            frequencies: vec![100.0, 200.0],
            spl_db: vec![0.0, 1.0],
            phase_deg: vec![0.0, 0.0],
            estimated_lag_samples: 0,
            impulse_response: vec![],
            impulse_time_ms: vec![],
            excess_group_delay_ms: vec![],
            thd_percent: vec![2.5],
            harmonic_distortion_db: vec![],
            rt60_ms: vec![],
            clarity_c50_db: vec![],
            clarity_c80_db: vec![],
            spectrogram_db: vec![],
        };
        let output = tempfile::NamedTempFile::new().unwrap();

        write_analysis_csv_extended(&result, output.path(), None, None, None).unwrap();
        let csv = std::fs::read_to_string(output.path()).unwrap();
        let rows: Vec<_> = csv.lines().collect();
        assert_eq!(rows[1].split(',').nth(3), Some("2.500000"));
        assert_eq!(rows[2].split(',').nth(3), Some("NaN"));

        let roundtrip = math_audio_dsp::analysis::read_analysis_csv(output.path()).unwrap();
        assert!(roundtrip.thd_percent[1].is_nan());

        result.thd_percent.clear();
        write_analysis_csv_extended(&result, output.path(), None, None, None).unwrap();
        let csv = std::fs::read_to_string(output.path()).unwrap();
        assert!(
            csv.lines()
                .skip(1)
                .all(|row| row.split(',').nth(3) == Some("NaN"))
        );
    }
}
