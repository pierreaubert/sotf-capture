//! iOS audio-route helpers for measurement capture.
//!
//! iOS exposes a single audio route (built-in mic/speaker, headset, or one
//! USB interface) instead of the desktop device list, and the OS owns route
//! selection through `AVAudioSession`. This module encodes that model: the
//! common session preferences, the channel limits of the built-in path,
//! and the app-side session setup capture depends on. The Swift bootstrap
//! (session category, microphone permission, `Info.plist` key) is in
//! README.md §iOS; call it before opening any cpal stream.
//!
//! After session activation, read the route again before planning a measurement.

// Rust guideline compliant 2026-02-21

/// Common preferences for the built-in route. USB devices can run at other rates.
pub const IOS_SAMPLE_RATES_HZ: &[u32] = &[44_100, 48_000];

/// Default preference to request before activating the audio session.
///
/// 48 kHz matches the measurement sweep grid used across SOTF tooling and
/// is the rate most iOS routes (including USB interfaces) prefer.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 48_000;

/// Maximum input channels on the built-in/headset path.
///
/// The built-in microphone is mono; stereo recording and anything wider
/// needs a USB audio interface via the Camera Adapter. The built-in
/// speaker/headset output path is stereo.
pub const BUILTIN_INPUT_CHANNELS: u16 = 1;

/// Choose a built-in route preference before session activation.
///
/// The OS can select a different rate. Use the active input and output
/// formats for a take, including when the preference was accepted.
#[must_use]
pub fn negotiate_sample_rate(requested: Option<u32>) -> u32 {
    match requested {
        Some(rate) if IOS_SAMPLE_RATES_HZ.contains(&rate) => rate,
        _ => DEFAULT_SAMPLE_RATE_HZ,
    }
}

/// Read the active duplex measurement rate after the app activates its audio session.
///
/// # Errors
///
/// Returns an error if either endpoint is unavailable or the rates disagree.
#[cfg(all(target_os = "ios", feature = "capture-io"))]
pub fn active_measurement_sample_rate() -> Result<u32, String> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let input = host
        .default_input_device()
        .ok_or("no active iOS input")?
        .default_input_config()
        .map_err(|err| format!("active iOS input format: {err}"))?;
    let output = host
        .default_output_device()
        .ok_or("no active iOS output")?
        .default_output_config()
        .map_err(|err| format!("active iOS output format: {err}"))?;
    if input.channels() == 0 || output.channels() == 0 {
        return Err("the active iOS route has no duplex channels".into());
    }
    duplex_rate(input.sample_rate(), output.sample_rate())
}

#[cfg(any(all(target_os = "ios", feature = "capture-io"), test))]
fn duplex_rate(input: u32, output: u32) -> Result<u32, String> {
    if input == 0 || input != output {
        return Err(format!(
            "iOS measurement needs a common active rate, input {input} Hz, output {output} Hz"
        ));
    }
    Ok(input)
}

/// Validate an input channel count for the built-in/headset route.
///
/// # Errors
///
/// Returns a message when `channels` is zero or exceeds
/// [`BUILTIN_INPUT_CHANNELS`]. USB interfaces negotiate their own width
/// through cpal; this guard covers only the built-in path, where asking
/// for stereo silently duplicates or drops the mono capsule feed.
pub fn check_builtin_input_channels(channels: u16) -> Result<(), String> {
    if channels == 0 || channels > BUILTIN_INPUT_CHANNELS {
        return Err(format!(
            "Built-in iOS input supports {BUILTIN_INPUT_CHANNELS} channel(s), got {channels}; \
             use a USB audio interface for multichannel capture"
        ));
    }
    Ok(())
}

/// App-side session setup capture requires on iOS.
///
/// cpal opens the `RemoteIO` unit but cannot set the session category, mode,
/// or microphone permission; the hosting app must apply this checklist
/// (Swift snippet in README.md §iOS) before the first stream opens,
/// otherwise input streams fail with permission errors.
pub const SESSION_SETUP_CHECKLIST: &str = "AVAudioSession: category .playAndRecord, mode .measurement, \
     setPreferredSampleRate, requestRecordPermission, NSMicrophoneUsageDescription in Info.plist";

#[cfg(test)]
mod tests {
    use super::{check_builtin_input_channels, negotiate_sample_rate};

    #[test]
    fn keeps_common_builtin_rate_preferences() {
        assert_eq!(negotiate_sample_rate(Some(44_100)), 44_100);
        assert_eq!(negotiate_sample_rate(Some(48_000)), 48_000);
    }

    #[test]
    fn measurement_uses_the_active_usb_clock_and_rejects_unknown_or_split_clocks() {
        assert_eq!(super::duplex_rate(96_000, 96_000), Ok(96_000));
        assert!(super::duplex_rate(44_100, 48_000).is_err());
        assert!(super::duplex_rate(0, 0).is_err());
    }

    #[test]
    fn falls_back_to_default_rate() {
        assert_eq!(
            negotiate_sample_rate(Some(96_000)),
            super::DEFAULT_SAMPLE_RATE_HZ
        );
        assert_eq!(negotiate_sample_rate(None), super::DEFAULT_SAMPLE_RATE_HZ);
    }

    #[test]
    fn validates_builtin_input_width() {
        assert!(check_builtin_input_channels(1).is_ok());
        assert!(check_builtin_input_channels(0).is_err());
        assert!(check_builtin_input_channels(2).is_err());
    }
}
