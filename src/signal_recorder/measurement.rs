/// Convert a measurement stimulus level in dBFS to a linear amplitude.
///
/// The level is clamped to ≤ 0 dBFS (amplitude ≤ 1.0): anything hotter is
/// hard-clamped sample-by-sample at the output,
/// which would turn the stimulus into a fully clipped sweep and silently
/// corrupt the measurement. Clamping here degrades a bad value to full
/// scale instead of a distorted signal. User-facing validation of hot
/// levels belongs to the CLI/UI layers, not this function.
#[cfg(any(test, feature = "capture-io"))]
pub(super) fn measurement_amplitude_from_level_db(level_db: f32) -> f32 {
    if !level_db.is_finite() {
        return 0.0;
    }
    10.0_f32.powf(level_db.min(0.0) / 20.0)
}

#[cfg(feature = "capture-io")]
pub(super) fn measurement_sample_format_rank(sample_format: cpal::SampleFormat) -> u8 {
    // Best first: native float path, then integer formats by bit depth
    // (quantization SNR grows ~6.02 dB per bit). The old table ranked
    // I64/U64 last, so an 8-bit format beat 16/64-bit ones and threw
    // away at least 48 dB of dynamic range.
    match sample_format {
        cpal::SampleFormat::F32 => 0,
        cpal::SampleFormat::F64 => 1,
        cpal::SampleFormat::I64 => 2,
        cpal::SampleFormat::U64 => 3,
        cpal::SampleFormat::I32 => 4,
        cpal::SampleFormat::U32 => 5,
        cpal::SampleFormat::I24 => 6,
        cpal::SampleFormat::U24 => 7,
        cpal::SampleFormat::I16 => 8,
        cpal::SampleFormat::U16 => 9,
        cpal::SampleFormat::I8 => 10,
        cpal::SampleFormat::U8 => 11,
        _ => 12,
    }
}
