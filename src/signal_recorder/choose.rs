use super::measurement::measurement_sample_format_rank;
use super::types::MeasurementInputConfig;
use super::types::MeasurementOutputConfig;

/// Choose the output stream config for a measurement take.
///
/// `preferred_channels` is the stream width the caller needs the
/// channel indices to be interpreted against (the device default
/// width, or an explicit layout width from the app layer). It is
/// honored exactly when a candidate offers it at the requested rate:
/// opening a stream narrower than the sink/layout width is what lets
/// ALSA/PipeWire reassign channel positions by count and remix a
/// mono measurement into FL+FR (sotf#258). Without a preference (or
/// when it is below `min_channels`), the smallest sufficient width
/// wins, which on native hardware is the device's fixed width.
pub(super) fn choose_measurement_output_config(
    supported: &[cpal::SupportedStreamConfigRange],
    min_channels: u16,
    sample_rate: u32,
    preferred_channels: Option<u16>,
) -> Result<MeasurementOutputConfig, String> {
    let requested_rate = sample_rate;
    let mut candidates: Vec<MeasurementOutputConfig> = supported
        .iter()
        .filter(|config| {
            config.channels() >= min_channels
                && config.min_sample_rate() <= requested_rate
                && config.max_sample_rate() >= requested_rate
        })
        .map(|config| MeasurementOutputConfig {
            channels: config.channels(),
            sample_rate: requested_rate,
            sample_format: config.sample_format(),
        })
        .collect();

    let preferred = preferred_channels.filter(|&p| p >= min_channels);
    if let Some(preferred) = preferred
        && candidates.iter().any(|c| c.channels == preferred)
    {
        // Exact preferred width exists: format quality decides.
        candidates.retain(|c| c.channels == preferred);
        candidates.sort_by_key(|config| measurement_sample_format_rank(config.sample_format));
    } else {
        candidates.sort_by_key(|config| {
            let format_rank = measurement_sample_format_rank(config.sample_format);
            (config.channels, format_rank)
        });
    }

    candidates.into_iter().next().ok_or_else(|| {
        let available = supported
            .iter()
            .map(|config| {
                format!(
                    "{:?}/{}ch/{}-{}Hz",
                    config.sample_format(),
                    config.channels(),
                    config.min_sample_rate(),
                    config.max_sample_rate()
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "No output stream config supports {min_channels} channels at {sample_rate}Hz. Available configs: {available}"
        )
    })
}

pub(super) fn choose_measurement_input_config(
    supported: &[cpal::SupportedStreamConfigRange],
    min_channels: u16,
    sample_rate: u32,
) -> Option<MeasurementInputConfig> {
    let requested_rate = sample_rate;
    let mut candidates: Vec<MeasurementInputConfig> = supported
        .iter()
        .filter(|config| {
            config.channels() >= min_channels
                && config.min_sample_rate() <= requested_rate
                && config.max_sample_rate() >= requested_rate
        })
        .map(|config| MeasurementInputConfig {
            channels: config.channels(),
            sample_rate: requested_rate,
            sample_format: config.sample_format(),
        })
        .collect();

    candidates.sort_by_key(|config| {
        let format_rank = measurement_sample_format_rank(config.sample_format);
        (config.channels, format_rank)
    });

    candidates.into_iter().next()
}
