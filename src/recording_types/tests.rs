use super::channel_recording::ChannelRecording;
use super::recording_device_config::RecordingDeviceConfig;
use super::types::MicrophonePreset;
use super::types::MicrophonePresetsConfig;

#[test]
fn recording_result_preserves_sample_rate_and_legacy_unknown() {
    let legacy = serde_json::json!({
        "channel": 0,
        "frequencies": [100.0, 1000.0],
        "magnitude_db": [0.0, 0.0],
        "phase_deg": [0.0, 0.0]
    });
    let mut result: super::RecordingResult = serde_json::from_value(legacy).unwrap();
    assert_eq!(result.sample_rate_hz, None);
    assert!(!result.can_reconstruct_impulse());
    assert!(
        serde_json::to_value(&result)
            .unwrap()
            .get("sample_rate_hz")
            .is_none()
    );
    for rate in [44_100, 48_000, 96_000] {
        result.sample_rate_hz = Some(rate);
        let restored: super::RecordingResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        assert_eq!(restored.sample_rate_hz, Some(rate));
        assert!(restored.can_reconstruct_impulse());
    }
    result.phase_deg.clear();
    assert!(!result.can_reconstruct_impulse());
    result.phase_deg = vec![0.0, 0.0];
    result.frequencies = vec![1000.0, 100.0];
    assert!(!result.can_reconstruct_impulse());
    result.frequencies = vec![100.0, 1000.0];
    result.magnitude_db[0] = f32::NAN;
    assert!(!result.can_reconstruct_impulse());
}

#[test]
fn measured_impulse_preserves_legacy_timing_and_rejects_invalid_axes() {
    let mut result: super::RecordingResult = serde_json::from_value(serde_json::json!({
        "channel": 0, "frequencies": [], "magnitude_db": [], "phase_deg": [],
        "impulse_time_ms": [-1.0, 0.0, 1.0],
        "impulse_response": [0.0, 1.0, 0.25]
    }))
    .unwrap();
    assert_eq!(result.sample_rate_hz, None);
    assert_eq!(
        result.measured_impulse(),
        Some(([-1.0, 0.0, 1.0].as_slice(), [0.0, 1.0, 0.25].as_slice()))
    );
    for times in [
        vec![],
        vec![0.0],
        vec![0.0, 0.0, 1.0],
        vec![1.0, 0.0, -1.0],
        vec![0.0, f32::NAN, 1.0],
    ] {
        result.impulse_time_ms = Some(times);
        assert!(result.measured_impulse().is_none());
    }
    result.impulse_time_ms = Some(vec![-1.0, 0.0, 1.0]);
    result.impulse_response = Some(vec![0.0, f32::INFINITY, 0.0]);
    assert!(result.measured_impulse().is_none());
}

#[test]
fn test_calibration_for_channel_returns_none_for_out_of_bounds() {
    let config = RecordingDeviceConfig::default();
    assert!(config.calibration_for_channel(5).is_none());
}

#[test]
fn test_calibration_for_channel_returns_path() {
    let config = RecordingDeviceConfig {
        mic_calibration_paths: vec![Some("/path/to/cal.txt".to_string())],
        ..Default::default()
    };
    assert_eq!(config.calibration_for_channel(0), Some("/path/to/cal.txt"));
}

#[test]
fn test_calibration_for_channel_returns_none_for_none_entry() {
    let config = RecordingDeviceConfig {
        mic_calibration_paths: vec![None, Some("/path.txt".to_string())],
        ..Default::default()
    };
    assert!(config.calibration_for_channel(0).is_none());
    assert_eq!(config.calibration_for_channel(1), Some("/path.txt"));
}

#[test]
fn test_set_calibration_grows_vec_beyond_channel_mappings() {
    let mut config = RecordingDeviceConfig::default();
    // Default has 1 channel_mapping, set calibration for channel 3
    config.set_calibration_for_channel(3, Some("/path.txt".to_string()));
    assert_eq!(config.mic_calibration_paths.len(), 4);
    assert_eq!(config.calibration_for_channel(3), Some("/path.txt"));
    // Intermediate entries should be None
    assert!(config.calibration_for_channel(1).is_none());
    assert!(config.calibration_for_channel(2).is_none());
}

#[test]
fn test_set_calibration_overwrites_existing() {
    let mut config = RecordingDeviceConfig::default();
    config.set_calibration_for_channel(0, Some("/old.txt".to_string()));
    config.set_calibration_for_channel(0, Some("/new.txt".to_string()));
    assert_eq!(config.calibration_for_channel(0), Some("/new.txt"));
}

#[test]
fn test_set_calibration_clear() {
    let mut config = RecordingDeviceConfig::default();
    config.set_calibration_for_channel(0, Some("/path.txt".to_string()));
    config.set_calibration_for_channel(0, None);
    assert!(config.calibration_for_channel(0).is_none());
}

#[test]
fn test_sync_calibration_paths_pads_to_channel_mappings() {
    let mut config = RecordingDeviceConfig {
        channel_mappings: vec![0, 1, 2],
        mic_calibration_paths: vec![Some("/path.txt".to_string())],
        ..Default::default()
    };
    config.sync_calibration_paths();
    assert_eq!(config.mic_calibration_paths.len(), 3);
    assert_eq!(config.calibration_for_channel(0), Some("/path.txt"));
    assert!(config.calibration_for_channel(1).is_none());
    assert!(config.calibration_for_channel(2).is_none());
}

#[test]
fn test_microphone_preset_serde_roundtrip() {
    let preset = MicrophonePreset {
        name: "UMIK-1".to_string(),
        device_name: "UMIK-1 USB".to_string(),
        channel_mappings: vec![0, 1],
        mic_calibration_paths: vec![
            Some("/cal/ch0.txt".to_string()),
            Some("/cal/ch1.txt".to_string()),
        ],
    };
    let json = serde_json::to_string(&preset).unwrap();
    let deserialized: MicrophonePreset = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.name, "UMIK-1");
    assert_eq!(deserialized.mic_calibration_paths.len(), 2);
}

#[test]
fn test_presets_config_serde_roundtrip() {
    let config = MicrophonePresetsConfig {
        presets: vec![MicrophonePreset {
            name: "Test".to_string(),
            device_name: "Device".to_string(),
            channel_mappings: vec![0],
            mic_calibration_paths: vec![None],
        }],
    };
    let json = serde_json::to_string(&config).unwrap();
    let deserialized: MicrophonePresetsConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.presets.len(), 1);
}

#[test]
fn test_channel_recording_lfe_detection() {
    // Exact match
    let rec = ChannelRecording::new(0, "LFE".to_string());
    assert_eq!(rec.sweep_start_freq, 10.0);
    assert_eq!(rec.sweep_end_freq, 500.0);

    // Case-insensitive
    let rec = ChannelRecording::new(0, "lfe".to_string());
    assert_eq!(rec.sweep_start_freq, 10.0);
    assert_eq!(rec.sweep_end_freq, 500.0);

    // "Sub" variant
    let rec = ChannelRecording::new(0, "Sub".to_string());
    assert_eq!(rec.sweep_start_freq, 10.0);
    assert_eq!(rec.sweep_end_freq, 500.0);

    // Non-LFE channel
    let rec = ChannelRecording::new(0, "L".to_string());
    assert_eq!(rec.sweep_start_freq, 20.0);
    assert_eq!(rec.sweep_end_freq, 20000.0);
}

#[test]
fn test_channel_recording_serde_backward_compat() {
    // Old format without sweep freq fields should deserialize with defaults
    let json = r#"{
            "channel_index": 0,
            "channel_name": "L",
            "state": "Empty",
            "result": null
        }"#;
    let rec: ChannelRecording = serde_json::from_str(json).unwrap();
    assert_eq!(rec.sweep_start_freq, 20.0);
    assert_eq!(rec.sweep_end_freq, 20000.0);
}

#[test]
fn test_recording_device_config_backward_compat_deserialization() {
    // Old format without mic_calibration_paths field
    let json = r#"{
            "device_id": "test",
            "device_name": "Test Device",
            "num_channels": 1,
            "sample_rate": 48000,
            "available_sample_rates": [48000],
            "channel_mappings": [0]
        }"#;
    let config: RecordingDeviceConfig = serde_json::from_str(json).unwrap();
    assert_eq!(
        config.mic_calibration_paths,
        [] as [std::option::Option<std::string::String>; 0]
    );
    assert!(config.calibration_for_channel(0).is_none());
}

/// In multi-mic mode, channel names get a " (Mic N)" suffix.
/// The LFE/Sub detection must still work so those channels get
/// the narrow 10-500 Hz sweep range, not the default 20-20000 Hz.
#[test]
fn test_lfe_sweep_bounds_with_mic_suffix() {
    // Single-mic: plain name → LFE detection works
    let single = ChannelRecording::new(0, "LFE".to_string());
    assert_eq!(single.sweep_start_freq, 10.0, "single-mic LFE start");
    assert_eq!(single.sweep_end_freq, 500.0, "single-mic LFE end");

    let single_sub = ChannelRecording::new(0, "Sub".to_string());
    assert_eq!(single_sub.sweep_start_freq, 10.0, "single-mic Sub start");
    assert_eq!(single_sub.sweep_end_freq, 500.0, "single-mic Sub end");

    // Multi-mic: name has " (Mic N)" suffix → LFE detection must still work
    let multi_lfe = ChannelRecording::with_mic(0, "LFE (Mic 1)".to_string(), 0);
    assert_eq!(multi_lfe.sweep_start_freq, 10.0, "multi-mic LFE start");
    assert_eq!(multi_lfe.sweep_end_freq, 500.0, "multi-mic LFE end");

    let multi_sub = ChannelRecording::with_mic(0, "Sub (Mic 2)".to_string(), 1);
    assert_eq!(multi_sub.sweep_start_freq, 10.0, "multi-mic Sub start");
    assert_eq!(multi_sub.sweep_end_freq, 500.0, "multi-mic Sub end");

    // Non-LFE channels must still get full range
    let multi_l = ChannelRecording::with_mic(0, "L (Mic 1)".to_string(), 0);
    assert_eq!(multi_l.sweep_start_freq, 20.0, "multi-mic L start");
    assert_eq!(multi_l.sweep_end_freq, 20000.0, "multi-mic L end");
}

// =========================================================================
// Recording config schema compatibility tests (QA-CORE-001)
// =========================================================================

#[test]
fn microphone_presets_config_ignores_unknown_fields() {
    let json = r#"{
        "presets": [
            {
                "name": "UMIK-1",
                "device_name": "UMIK-1 USB",
                "channel_mappings": [0, 1],
                "mic_calibration_paths": ["/cal/ch0.txt", null],
                "future_field": "ignored"
            }
        ],
        "unknown_nested": {"x": 1}
    }"#;

    let config: MicrophonePresetsConfig = serde_json::from_str(json).unwrap();
    assert_eq!(config.presets.len(), 1);
    assert_eq!(config.presets[0].name, "UMIK-1");
}

#[test]
fn microphone_presets_config_serde_roundtrip() {
    let config = MicrophonePresetsConfig {
        presets: vec![MicrophonePreset {
            name: "Test".to_string(),
            device_name: "Device".to_string(),
            channel_mappings: vec![0, 1],
            mic_calibration_paths: vec![Some("/cal/ch0.txt".to_string()), None],
        }],
    };

    let json = serde_json::to_string(&config).unwrap();
    let decoded: MicrophonePresetsConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.presets.len(), config.presets.len());
    assert_eq!(decoded.presets[0].name, config.presets[0].name);
}

#[test]
fn recording_device_config_missing_optional_defaults() {
    // Old format without mic_calibration_paths, num_positions, ctc fields
    let json = r#"{
        "device_id": "test",
        "device_name": "Test Device",
        "num_channels": 1,
        "sample_rate": 48000,
        "available_sample_rates": [48000],
        "channel_mappings": [0]
    }"#;

    let config: RecordingDeviceConfig = serde_json::from_str(json).unwrap();
    assert_eq!(
        config.mic_calibration_paths,
        [] as [std::option::Option<std::string::String>; 0]
    );
    assert_eq!(config.num_positions, 1);
}

#[test]
fn playback_device_config_serde_roundtrip() {
    use super::playback_device_config::PlaybackDeviceConfig;

    let config = PlaybackDeviceConfig::default();
    let json = serde_json::to_string(&config).unwrap();
    let decoded: PlaybackDeviceConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.device_id, config.device_id);
    assert_eq!(decoded.num_channels, config.num_channels);
    assert_eq!(decoded.sample_rate, config.sample_rate);
}

#[test]
fn synchronized_sweep_and_thd_compression_json_roundtrip() {
    use super::{RecordingResult, RecordingSignalType};
    use crate::recording_helpers::signal_type_for;
    use crate::signal_recorder::{SignalParams, SignalType, prepare_measurement_signal};

    assert_eq!(
        signal_type_for(RecordingSignalType::SynchronizedSweep),
        SignalType::SynchronizedSweep
    );
    let signal = prepare_measurement_signal(
        SignalType::SynchronizedSweep,
        &SignalParams::SynchronizedSweep {
            start_freq: 20.0,
            end_freq: 20_000.0,
            amp: 0.5,
        },
        1.5,
        48_000,
    )
    .expect("synchronized sweep prepares");
    assert_ne!(signal.len(), 0);

    // Fundamental 0 dB; H2 = H3 = -20 dB absolute -> relative THD =
    // 10*log10(2 * 10^(-2) / 1) = -16.9897 dB.
    let thd_db = RecordingResult::compute_thd_db_series(
        &[0.0_f32, 0.0],
        None,
        Some(&[vec![-20.0_f32, -30.0], vec![-20.0_f32, -30.0]]),
    )
    .expect("thd_db computed");
    assert!((thd_db[0] - (-16.989_700_043)).abs() < 1e-5);
    assert!((thd_db[1] - (-26.989_700_043)).abs() < 1e-5);

    let comp_db = RecordingResult::compute_two_level_compression_db(
        &[75.0_f32, 75.0],
        &[83.5_f32, 85.2],
        10.0,
    )
    .expect("compression_db computed");
    assert!((comp_db[0] - (-1.5)).abs() < 1e-5);
    assert_eq!(comp_db[1], 0.0);

    let rec = RecordingResult {
        channel: 0,
        sample_rate_hz: Some(48_000),
        frequencies: vec![35.0, 200.0],
        magnitude_db: vec![75.0, 75.0],
        phase_deg: vec![0.0, 0.0],
        thd_db: Some(thd_db.clone()),
        compression_db: Some(comp_db.clone()),
        ..Default::default()
    };
    let json = serde_json::to_string(&rec).unwrap();
    assert!(json.contains("\"thd_db\""));
    assert!(json.contains("\"compression_db\""));
    let restored: RecordingResult = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.thd_db, Some(thd_db));
    assert_eq!(restored.compression_db, Some(comp_db));
}

#[test]
fn speaker_configuration_round_trips_unique_channel_counts() {
    use super::speaker_configuration::SpeakerConfiguration;
    // 4, 14 and 16 channels each belong to exactly one preset; mapping
    // them to Custom (2 channels) broke the round-trip.
    assert_eq!(
        SpeakerConfiguration::from_channel_count(4),
        SpeakerConfiguration::Stereo22
    );
    assert_eq!(
        SpeakerConfiguration::from_channel_count(14),
        SpeakerConfiguration::Immersive914
    );
    assert_eq!(
        SpeakerConfiguration::from_channel_count(16),
        SpeakerConfiguration::Immersive916
    );
    for config in SpeakerConfiguration::all() {
        if SpeakerConfiguration::all()
            .iter()
            .filter(|other| other.channel_count() == config.channel_count())
            .count()
            == 1
        {
            assert_eq!(
                SpeakerConfiguration::from_channel_count(config.channel_count()).channel_count(),
                config.channel_count()
            );
        }
    }
}

#[test]
fn thd_db_series_is_relative_to_fundamental() {
    use super::RecordingResult;
    // Harmonic curves are absolute 20*log10|Hk| (math-dsp producer).
    // Fundamental -20 dB with H2 = H3 = -40 dB absolute gives
    // 10*log10((10^-4 + 10^-4) / 10^-2) = -16.9897 dB relative
    // (Wolfram check 2); the old code reported -36.9897 dB.
    let thd = RecordingResult::compute_thd_db_series(
        &[-20.0_f32],
        None,
        Some(&[vec![-40.0_f32], vec![-40.0_f32]]),
    )
    .expect("thd computed");
    assert!((thd[0] - (-16.989_700_043)).abs() < 1e-5, "got {}", thd[0]);
}

#[test]
fn thd_db_series_harmonics_and_percent_paths_agree() {
    use super::RecordingResult;
    // H4 alone at -20 dB (fundamental 0 dB) is 10% THD = -20 dB; the
    // harmonics path must not drop H4/H5 that the percent path includes.
    let via_harmonics = RecordingResult::compute_thd_db_series(
        &[0.0_f32],
        None,
        Some(&[
            vec![-120.0_f32],
            vec![-120.0_f32],
            vec![-20.0_f32],
            vec![-120.0_f32],
        ]),
    )
    .expect("thd computed");
    let via_percent = RecordingResult::compute_thd_db_series(&[0.0_f32], Some(&[10.0_f32]), None)
        .expect("thd computed");
    assert!(
        (via_harmonics[0] - (-20.0)).abs() < 0.01,
        "got {}",
        via_harmonics[0]
    );
    assert!((via_harmonics[0] - via_percent[0]).abs() < 0.01);
}

#[test]
fn compression_non_finite_bin_is_nan_not_perfect_linearity() {
    use super::RecordingResult;
    // 0.0 dB means "no compression"; a missing (NaN) measurement must
    // stay distinguishable from it.
    let comp = RecordingResult::compute_two_level_compression_db(&[75.0], &[f32::NAN], 10.0)
        .expect("compression computed");
    assert!(comp[0].is_nan(), "got {}", comp[0]);
}

#[test]
fn thd_missing_bins_are_gaps_not_pristine_minus_120() {
    use super::RecordingResult;
    // -120 dB is a valid THD measurement, so bins with no measured
    // fundamental, no measured harmonic, or a missing percent value
    // must stay NaN gaps exactly like the sibling sparse series; the
    // old code fabricated -120 dB (0.0001 % THD) for all three.
    let no_harmonic =
        RecordingResult::compute_thd_db_series(&[0.0_f32], None, Some(&[vec![f32::NAN]]))
            .expect("thd computed");
    assert!(no_harmonic[0].is_nan(), "got {}", no_harmonic[0]);
    let no_fundamental =
        RecordingResult::compute_thd_db_series(&[f32::NAN], None, Some(&[vec![-40.0_f32]]))
            .expect("thd computed");
    assert!(no_fundamental[0].is_nan(), "got {}", no_fundamental[0]);
    let no_percent =
        RecordingResult::compute_thd_db_series(&[0.0_f32, 0.0], Some(&[10.0_f32, f32::NAN]), None)
            .expect("thd computed");
    assert!(
        (no_percent[0] - (-20.0)).abs() < 1e-9,
        "got {}",
        no_percent[0]
    );
    assert!(no_percent[1].is_nan(), "got {}", no_percent[1]);
}

#[test]
fn thd_percent_series_must_match_fundamental_grid() {
    use super::RecordingResult;
    // The harmonics path already refuses mismatched grids; the percent
    // fallback stored a length-1 series beside a length-2 fundamental.
    assert!(
        RecordingResult::compute_thd_db_series(&[0.0_f32, 0.0], Some(&[10.0_f32]), None).is_none()
    );
    // All-negative percent values carry no usable bins and must return None.
    assert!(
        RecordingResult::compute_thd_db_series(&[0.0_f32, 0.0], Some(&[-1.0_f32, -2.0]), None)
            .is_none()
    );
}

#[test]
fn sparse_f64_and_harmonic_gaps_survive_json_round_trip() {
    use super::RecordingResult;
    // serde_json writes NaN as null, and reading null back into f64
    // fails: without the sparse adapters one missing compression bin
    // (which compute_two_level_compression_db deliberately produces)
    // made the whole RecordingResult un-deserializable.
    let rec = RecordingResult {
        thd_db: Some(vec![-20.0, f64::NAN]),
        compression_db: RecordingResult::compute_two_level_compression_db(
            &[75.0, 75.0],
            &[85.0, f32::NAN],
            10.0,
        ),
        harmonic_distortion_db: Some(vec![vec![-40.0_f32, f32::NAN]]),
        spectrogram_db: Some(vec![vec![-60.0_f32, f32::NEG_INFINITY]]),
        ..Default::default()
    };
    let json = serde_json::to_string(&rec).unwrap();
    assert!(json.contains("null"), "gaps encode as null: {json}");
    let restored: RecordingResult = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.thd_db.as_ref().unwrap()[0], -20.0);
    assert!(restored.thd_db.as_ref().unwrap()[1].is_nan());
    assert_eq!(restored.compression_db.as_ref().unwrap()[0], 0.0);
    assert!(restored.compression_db.as_ref().unwrap()[1].is_nan());
    assert_eq!(
        restored.harmonic_distortion_db.as_ref().unwrap()[0][0],
        -40.0
    );
    assert!(restored.harmonic_distortion_db.as_ref().unwrap()[0][1].is_nan());
    assert_eq!(restored.spectrogram_db.as_ref().unwrap()[0][0], -60.0);
    assert!(restored.spectrogram_db.as_ref().unwrap()[0][1].is_nan());
}

#[test]
fn speaker_configuration_channel_counts_round_trip_for_every_preset() {
    use super::speaker_configuration::SpeakerConfiguration;
    // Ambiguous counts (8, 10, 12) may resolve to any preset, but a
    // preset with the same count: 12 used to fall through to Custom
    // and report 2 channels, silently losing 10.
    for config in SpeakerConfiguration::all() {
        assert_eq!(
            SpeakerConfiguration::from_channel_count(config.channel_count()).channel_count(),
            config.channel_count(),
            "preset {config:?}"
        );
    }
}

#[test]
fn total_interface_channels_is_the_stream_width() {
    use super::channel_mapping::ChannelMapping;
    use super::playback_device_config::PlaybackDeviceConfig;
    // interface_channels are physical output indices: [0] and [3]
    // need a 4-wide stream, not a 2-wide one (the summed count).
    let mut config = PlaybackDeviceConfig {
        channel_mappings: vec![
            ChannelMapping::single(0, "L"),
            ChannelMapping::single(3, "R"),
        ],
        ..Default::default()
    };
    assert_eq!(config.total_interface_channels(), 4);
    config.sync_channel_count();
    assert_eq!(config.num_channels, 4);
    config.channel_mappings.clear();
    assert_eq!(config.total_interface_channels(), 0);
}
