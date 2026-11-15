use super::super::choose::choose_measurement_input_config;
use super::super::choose::choose_measurement_output_config;

fn supported_stream_config(
    sample_format: cpal::SampleFormat,
    channels: u16,
    min_sample_rate: u32,
    max_sample_rate: u32,
) -> cpal::SupportedStreamConfigRange {
    cpal::SupportedStreamConfigRange::new(
        channels,
        min_sample_rate,
        max_sample_rate,
        cpal::SupportedBufferSize::Unknown,
        sample_format,
    )
}

#[test]
fn measurement_output_config_accepts_pipewire_s24() {
    let configs = vec![supported_stream_config(
        cpal::SampleFormat::I24,
        6,
        44_100,
        96_000,
    )];

    let selected = choose_measurement_output_config(&configs, 6, 96_000, None)
        .expect("S24_3LE-style output config should be selectable");

    assert_eq!(selected.channels, 6);
    assert_eq!(selected.sample_rate, 96_000);
    assert_eq!(selected.sample_format, cpal::SampleFormat::I24);
}

#[test]
fn measurement_input_config_accepts_pipewire_s24() {
    let configs = vec![supported_stream_config(
        cpal::SampleFormat::I24,
        1,
        48_000,
        96_000,
    )];

    let selected = choose_measurement_input_config(&configs, 1, 48_000)
        .expect("S24_3LE-style input config should be selectable");

    assert_eq!(selected.channels, 1);
    assert_eq!(selected.sample_rate, 48_000);
    assert_eq!(selected.sample_format, cpal::SampleFormat::I24);
}

#[test]
fn measurement_config_prefers_float_then_24_bit_integer() {
    let configs = vec![
        supported_stream_config(cpal::SampleFormat::I16, 2, 48_000, 48_000),
        supported_stream_config(cpal::SampleFormat::I24, 2, 48_000, 48_000),
        supported_stream_config(cpal::SampleFormat::F32, 2, 48_000, 48_000),
    ];

    let selected = choose_measurement_output_config(&configs, 2, 48_000, None)
        .expect("output config should be selectable");

    assert_eq!(selected.channels, 2);
    assert_eq!(selected.sample_format, cpal::SampleFormat::F32);
}

#[test]
fn measurement_config_prefers_24_bit_integer_over_16_bit() {
    let configs = vec![
        supported_stream_config(cpal::SampleFormat::I16, 2, 48_000, 48_000),
        supported_stream_config(cpal::SampleFormat::I24, 2, 48_000, 48_000),
    ];

    let selected = choose_measurement_output_config(&configs, 2, 48_000, None)
        .expect("output config should be selectable");

    assert_eq!(selected.channels, 2);
    assert_eq!(selected.sample_format, cpal::SampleFormat::I24);
}

#[test]
fn measurement_config_opens_at_preferred_width_not_narrowest() {
    // Software-PCM shape: every width from 1 is offered. Without the
    // preference the narrowest sufficient width won and PipeWire
    // reassigned positions by count (sotf#258).
    let configs: Vec<_> = (1..=8)
        .map(|ch| supported_stream_config(cpal::SampleFormat::F32, ch, 48_000, 48_000))
        .collect();

    let selected = choose_measurement_output_config(&configs, 1, 48_000, Some(8))
        .expect("preferred width should be selectable");
    assert_eq!(selected.channels, 8);

    // A preferred width below the minimum cannot truncate the stream.
    let selected = choose_measurement_output_config(&configs, 6, 48_000, Some(2))
        .expect("smallest sufficient width should be selectable");
    assert_eq!(selected.channels, 6);

    // Without a preference the historical narrowest choice remains
    // (native hardware exposes a single fixed width anyway).
    let selected = choose_measurement_output_config(&configs, 3, 48_000, None)
        .expect("config should be selectable");
    assert_eq!(selected.channels, 3);
}
