use super::classify::{has_software_pcm_signature, is_plausible_sample_rate};
use super::device::device_matches;
use super::device::device_matches_str;
use super::find::find_real_output_device;
use super::is::is_asio_device;
use super::misc::format_to_string;
use super::strip::strip_asio_prefix;
#[cfg(target_os = "windows")]
use super::strip::strip_duplicate_prefixes_windows;
use super::types::AudioConfig;
use super::types::AudioDevice;
use super::types::AudioState;
use super::types::SharedAudioState;
#[cfg(target_os = "linux")]
use super::types::deduplicate_linux_devices;
use cpal::traits::{DeviceTrait, HostTrait};
use std::collections::HashMap;

/// Get the appropriate cpal Host for a device identifier.
///
/// On Windows with the `asio` feature enabled, if the identifier starts with "ASIO:",
/// returns the ASIO host. Otherwise returns the default host (WASAPI on Windows,
/// `CoreAudio` on macOS, ALSA on Linux).
///
/// # ASIO Usage
///
/// To use an ASIO device, prefix the device name with "ASIO:":
/// ```text
/// "ASIO:Focusrite USB ASIO"     -> uses ASIO host, device "Focusrite USB ASIO"
/// "Focusrite USB ASIO"          -> uses default host (WASAPI)
/// "Built-in Output"             -> uses default host
/// ```
///
/// ASIO provides lower latency (~2-5ms vs WASAPI's ~10-30ms) but requires:
/// - ASIO drivers installed for the audio hardware
/// - The `asio` feature enabled at build time (requires Steinberg ASIO SDK)
/// - Exclusive device access (other apps can't use the device simultaneously)
#[must_use]
pub fn get_host_for_device(device_identifier: Option<&str>) -> cpal::Host {
    #[cfg(target_os = "linux")]
    super::alsa_error_handler::install_alsa_error_handler();
    #[cfg(all(target_os = "windows", feature = "asio"))]
    {
        if let Some(id) = device_identifier {
            if is_asio_device(id) {
                let asio_name = strip_asio_prefix(id);
                log::info!("[AUDIO] ASIO device requested: '{asio_name}', initializing ASIO host");

                match cpal::host_from_id(cpal::HostId::Asio) {
                    Ok(host) => {
                        log::info!("[AUDIO] ASIO host initialized successfully");
                        return host;
                    }
                    Err(e) => {
                        log::error!(
                            "[AUDIO] Failed to initialize ASIO host: {e}. Falling back to default host."
                        );
                    }
                }
            }
        }
    }

    #[cfg(not(all(target_os = "windows", feature = "asio")))]
    if let Some(id) = device_identifier
        && is_asio_device(id)
    {
        #[cfg(not(target_os = "windows"))]
        log::warn!(
            "[AUDIO] ASIO device '{}' requested but ASIO is only available on Windows",
            strip_asio_prefix(id)
        );
        #[cfg(all(target_os = "windows", not(feature = "asio")))]
        log::warn!(
            "[AUDIO] ASIO device '{}' requested but the 'asio' feature is not enabled. \
             Rebuild with --features asio to enable ASIO support.",
            strip_asio_prefix(id)
        );
    }

    cpal::default_host()
}

/// Extract device info from cpal device using `description()` and `id()`
fn get_device_info<D: DeviceTrait>(device: &D) -> Option<(String, Option<String>, Option<String>)> {
    // Get display name from description
    let desc = device.description().ok()?;
    let name = desc.name().to_string();
    // Build extended display info from manufacturer and interface type
    let mut info_parts = Vec::new();
    if let Some(manufacturer) = desc.manufacturer() {
        info_parts.push(manufacturer.to_string());
    }
    let interface_str = format!("{:?}", desc.interface_type());
    if interface_str != "Unknown" {
        info_parts.push(interface_str);
    }
    let display_info = if info_parts.is_empty() {
        None
    } else {
        Some(info_parts.join(" - "))
    };

    // Get stable device ID for persistence
    let device_id = device.id().ok().map(|id| id.to_string());

    Some((name, device_id, display_info))
}

/// Get information about all available audio devices
///
/// # Errors
/// Returns an error if input or output devices cannot be enumerated.
#[expect(
    clippy::too_many_lines,
    reason = "Device enumeration and negotiation keep platform-specific fallbacks in one ordered routine."
)]
pub fn get_audio_devices() -> Result<HashMap<String, Vec<AudioDevice>>, String> {
    #[cfg(target_os = "linux")]
    super::alsa_error_handler::install_alsa_error_handler();
    let host = cpal::default_host();
    let mut devices_map = HashMap::new();

    // Get input devices
    let mut input_devices = Vec::new();
    match host.input_devices() {
        Ok(devices) => {
            let default_input = host.default_input_device();
            let default_input_id = default_input.as_ref().and_then(|d| d.id().ok());

            // WORKAROUND: On macOS, collecting devices into a Vec first can prevent
            // crashes caused by iterator issues with CoreAudio
            let device_vec: Vec<_> = devices.collect();
            for device in device_vec {
                if let Some((name, device_id, display_info)) = get_device_info(&device) {
                    // Compare by device ID if available, otherwise by name
                    let is_default = match (&device_id, &default_input_id) {
                        (Some(id), Some(default_id)) => id == &default_id.to_string(),
                        _ => false,
                    };

                    // Collect the supported ranges once: on ALSA each
                    // query re-probes the PCM, and this runs twice per
                    // device below (config synthesis + default pick).
                    let ranges: Vec<cpal::SupportedStreamConfigRange> = device
                        .supported_input_configs()
                        .map(|configs| configs.collect())
                        .unwrap_or_default();

                    // Get supported configurations
                    let mut supported_configs = Vec::new();
                    {
                        for config_range in &ranges {
                            // Add min and max sample rate configs
                            for sample_rate in [
                                config_range.min_sample_rate(),
                                config_range.max_sample_rate(),
                            ]
                            .into_iter()
                            .filter(|rate| is_plausible_sample_rate(*rate))
                            {
                                // Only include valid channel configurations (1 or 2 for input devices)
                                let max_channels = config_range.channels();
                                let channel_configs: Vec<u16> = if max_channels == 1 {
                                    vec![1]
                                } else if max_channels >= 2 {
                                    vec![1, 2] // Most inputs are mono or stereo
                                } else {
                                    vec![max_channels] // Fallback to device max
                                };

                                for &channels in &channel_configs {
                                    supported_configs.push(AudioConfig {
                                        sample_rate,
                                        channels,
                                        buffer_size: None,
                                        sample_format: format_to_string(
                                            config_range.sample_format(),
                                        ),
                                    });
                                }
                            }
                        }
                    }

                    // Get configuration with most channels (instead of default)
                    // Use current/default sample rate, not max
                    let (default_config, available_sample_rates) = if !ranges.is_empty() {
                        let configs = &ranges;

                        // Find config with most channels
                        let max_channel_config =
                            configs.iter().max_by_key(|config| config.channels());

                        // Software PCMs (PipeWire/Pulse/plug) enumerate
                        // fictional widths: every channel count from 1
                        // and/or rates up to u32::MAX. For those, the
                        // enumerated maximum is meaningless — the
                        // device default config is the real width.
                        let width_is_fictional = has_software_pcm_signature(
                            &configs.iter().map(|c| c.channels()).collect::<Vec<_>>(),
                            configs
                                .iter()
                                .map(|c| c.max_sample_rate())
                                .max()
                                .unwrap_or(0),
                        );

                        // Get current sample rate from device default
                        let current_sample_rate = device
                            .default_input_config()
                            .map_or(48000, |cfg| cfg.sample_rate()); // Fallback to 48kHz

                        let default_cfg = if width_is_fictional {
                            device.default_input_config().ok().map(|cfg| AudioConfig {
                                sample_rate: cfg.sample_rate(),
                                channels: cfg.channels(),
                                buffer_size: None,
                                sample_format: format_to_string(cfg.sample_format()),
                            })
                        } else {
                            None
                        }
                        .or_else(|| {
                            max_channel_config.map(|config| {
                                // Use current sample rate, clamped to supported range
                                let sample_rate = current_sample_rate
                                    .max(config.min_sample_rate())
                                    .min(config.max_sample_rate());

                                AudioConfig {
                                    sample_rate,
                                    channels: config.channels(),
                                    buffer_size: None,
                                    sample_format: format_to_string(config.sample_format()),
                                }
                            })
                        });

                        // Collect all available sample rates across all configs
                        let mut sample_rates = std::collections::HashSet::new();
                        for config in configs.iter() {
                            for rate in [config.min_sample_rate(), config.max_sample_rate()]
                                .into_iter()
                                .filter(|rate| is_plausible_sample_rate(*rate))
                            {
                                sample_rates.insert(rate);
                            }
                            // Add common rates if in range
                            for &rate in &[44100, 48000, 88200, 96000, 176_400, 192_000] {
                                if rate >= config.min_sample_rate()
                                    && rate <= config.max_sample_rate()
                                {
                                    sample_rates.insert(rate);
                                }
                            }
                        }
                        let mut rates: Vec<u32> = sample_rates.into_iter().collect();
                        rates.sort_unstable();

                        (default_cfg, rates)
                    } else {
                        (None, Vec::new())
                    };

                    // Report what we detected
                    if let Some(ref cfg) = default_config {
                        let rate_range = match (
                            available_sample_rates.first(),
                            available_sample_rates.last(),
                        ) {
                            (Some(rate), Some(_)) if available_sample_rates.len() == 1 => {
                                format!("{rate} Hz")
                            }
                            (Some(first), Some(last)) => format!("{first}-{last} Hz"),
                            _ => "unknown".to_string(),
                        };
                        format!(
                            "{} ch, {} (current: {} Hz)",
                            cfg.channels, rate_range, cfg.sample_rate
                        )
                    } else {
                        "unknown".to_string()
                    };

                    input_devices.push(AudioDevice {
                        device_id,
                        name,
                        display_info,
                        is_input: true,
                        is_default,
                        supported_configs,
                        default_config,
                        available_sample_rates,
                    });
                }
            }
        }
        Err(e) => {
            log::debug!("[AUDIO ERROR] Failed to enumerate input devices: {e}");
            // Continue with empty input devices list rather than failing completely
        }
    }

    // Get output devices
    let mut output_devices = Vec::new();
    match host.output_devices() {
        Ok(devices) => {
            let default_output = host.default_output_device();
            let default_output_id = default_output.as_ref().and_then(|d| d.id().ok());

            // WORKAROUND: On macOS, collecting devices into a Vec first can prevent
            // crashes caused by iterator issues with CoreAudio
            let device_vec: Vec<_> = devices.collect();
            for device in device_vec {
                if let Some((name, device_id, display_info)) = get_device_info(&device) {
                    // Compare by device ID if available
                    let is_default = match (&device_id, &default_output_id) {
                        (Some(id), Some(default_id)) => id == &default_id.to_string(),
                        _ => false,
                    };

                    // Collect the supported ranges once (see input path).
                    let ranges: Vec<cpal::SupportedStreamConfigRange> = device
                        .supported_output_configs()
                        .map(|configs| configs.collect())
                        .unwrap_or_default();

                    // Get supported configurations
                    let mut supported_configs = Vec::new();
                    {
                        for config_range in &ranges {
                            // Add common sample rates
                            for sample_rate in [
                                44100,
                                48000,
                                88200,
                                96000,
                                176_400,
                                192_000,
                                config_range.min_sample_rate(),
                                config_range.max_sample_rate(),
                            ] {
                                if sample_rate < config_range.min_sample_rate()
                                    || sample_rate > config_range.max_sample_rate()
                                {
                                    continue;
                                }
                                // Common channel configurations
                                for &channels in &[1, 2, config_range.channels()] {
                                    if channels > config_range.channels() {
                                        continue;
                                    }

                                    // Avoid duplicates
                                    let config = AudioConfig {
                                        sample_rate,
                                        channels,
                                        buffer_size: None,
                                        sample_format: format_to_string(
                                            config_range.sample_format(),
                                        ),
                                    };

                                    if !supported_configs.iter().any(|c: &AudioConfig| {
                                        c.sample_rate == config.sample_rate
                                            && c.channels == config.channels
                                            && c.sample_format == config.sample_format
                                    }) {
                                        supported_configs.push(config);
                                    }
                                }
                            }
                        }
                    }

                    // Get configuration with most channels (instead of default)
                    // Use current/default sample rate, not max
                    let (default_config, available_sample_rates) = if !ranges.is_empty() {
                        let configs = &ranges;

                        for (idx, cfg) in configs.iter().enumerate() {
                            log::debug!(
                                "[AUDIO] Output device '{}' config range [{}]: channels={}, sample_rate={}..{}, format={:?}",
                                name,
                                idx,
                                cfg.channels(),
                                cfg.min_sample_rate(),
                                cfg.max_sample_rate(),
                                cfg.sample_format(),
                            );
                        }

                        // Find config with most channels
                        let max_channel_config =
                            configs.iter().max_by_key(|config| config.channels());

                        // Software PCMs (PipeWire/Pulse/plug) enumerate
                        // fictional widths (see input path): trust the
                        // device default config, not the enumerated max.
                        let width_is_fictional = has_software_pcm_signature(
                            &configs.iter().map(|c| c.channels()).collect::<Vec<_>>(),
                            configs
                                .iter()
                                .map(|c| c.max_sample_rate())
                                .max()
                                .unwrap_or(0),
                        );

                        // Get current sample rate from device default
                        let current_sample_rate = device
                            .default_output_config()
                            .map_or(48000, |cfg| cfg.sample_rate()); // Fallback to 48kHz

                        let default_cfg = if width_is_fictional {
                            device.default_output_config().ok().map(|cfg| AudioConfig {
                                sample_rate: cfg.sample_rate(),
                                channels: cfg.channels(),
                                buffer_size: None,
                                sample_format: format_to_string(cfg.sample_format()),
                            })
                        } else {
                            None
                        }
                        .or_else(|| {
                            max_channel_config.map(|config| {
                                // Use current sample rate, clamped to supported range
                                let sample_rate = current_sample_rate
                                    .max(config.min_sample_rate())
                                    .min(config.max_sample_rate());

                                AudioConfig {
                                    sample_rate,
                                    channels: config.channels(),
                                    buffer_size: None,
                                    sample_format: format_to_string(config.sample_format()),
                                }
                            })
                        });

                        // Collect all available sample rates across all configs
                        let mut sample_rates = std::collections::HashSet::new();
                        for config in configs.iter() {
                            for rate in [config.min_sample_rate(), config.max_sample_rate()]
                                .into_iter()
                                .filter(|rate| is_plausible_sample_rate(*rate))
                            {
                                sample_rates.insert(rate);
                            }
                            // Add common rates if in range
                            for &rate in &[44100, 48000, 88200, 96000, 176_400, 192_000] {
                                if rate >= config.min_sample_rate()
                                    && rate <= config.max_sample_rate()
                                {
                                    sample_rates.insert(rate);
                                }
                            }
                        }
                        let mut rates: Vec<u32> = sample_rates.into_iter().collect();
                        rates.sort_unstable();

                        (default_cfg, rates)
                    } else {
                        (None, Vec::new())
                    };

                    // Report what we detected - don't make assumptions
                    if let Some(ref cfg) = default_config {
                        let rate_range = match (
                            available_sample_rates.first(),
                            available_sample_rates.last(),
                        ) {
                            (Some(rate), Some(_)) if available_sample_rates.len() == 1 => {
                                format!("{rate} Hz")
                            }
                            (Some(first), Some(last)) => format!("{first}-{last} Hz"),
                            _ => "unknown".to_string(),
                        };
                        format!(
                            "{} ch, {} (current: {} Hz)",
                            cfg.channels, rate_range, cfg.sample_rate
                        )
                    } else {
                        "unknown".to_string()
                    };

                    output_devices.push(AudioDevice {
                        device_id,
                        name,
                        display_info,
                        is_input: false,
                        is_default,
                        supported_configs,
                        default_config,
                        available_sample_rates,
                    });
                }
            }
        }
        Err(e) => {
            log::debug!("[AUDIO ERROR] Failed to enumerate output devices: {e}");
            // Continue with empty output devices list rather than failing completely
        }
    }

    // On Linux/ALSA, cpal exposes many virtual device nodes per physical card
    // (hw:0, plughw:0, default, sysdefault, front:*, surround*:*, etc.).
    // Group them by hardware name so the user sees one entry per physical device.
    #[cfg(target_os = "linux")]
    let input_devices = deduplicate_linux_devices(input_devices)?;
    #[cfg(target_os = "linux")]
    let output_devices = deduplicate_linux_devices(output_devices)?;

    // On Windows, WASAPI reports names like "Speakers (RME Fireface UCX)".
    // When multiple devices share the same prefix, strip it so only the
    // distinguishing part remains.
    #[cfg(target_os = "windows")]
    let input_devices = strip_duplicate_prefixes_windows(input_devices);
    #[cfg(target_os = "windows")]
    let output_devices = strip_duplicate_prefixes_windows(output_devices);

    devices_map.insert("input".to_string(), input_devices);
    devices_map.insert("output".to_string(), output_devices);

    // Check if no devices were found at all
    // Note: Using map_or instead of is_none_or for Rust 1.90.0 stability
    // (is_none_or requires Rust 1.82.0+)
    #[allow(clippy::unnecessary_map_or)]
    if devices_map
        .get("input")
        .map_or(true, std::vec::Vec::is_empty)
        && devices_map
            .get("output")
            .map_or(true, std::vec::Vec::is_empty)
    {
        log::debug!("[AUDIO WARNING] No audio devices found on the system");
    }

    Ok(devices_map)
}

/// Fast output-only enumeration for control-plane listing.
///
/// [`get_audio_devices`] synthesizes supported-config lists from every
/// PCM's full range set; on an ALSA/PipeWire desktop that is seconds
/// of probing (~60 PCM nodes × per-format queries), which must not
/// sit on a daemon's startup, shutdown or IPC path. This variant asks
/// each output only for its identity and default config, then applies
/// the same platform deduplication. `supported_configs` is empty and
/// `available_sample_rates` holds just the default rate; callers that
/// need real capability negotiation must use [`get_audio_devices`]
/// or query the chosen device directly.
///
/// # Errors
/// Returns an error if output devices cannot be enumerated at all.
pub fn list_output_devices() -> Result<Vec<AudioDevice>, String> {
    #[cfg(target_os = "linux")]
    super::alsa_error_handler::install_alsa_error_handler();
    let host = cpal::default_host();
    let default_output_id = host
        .default_output_device()
        .and_then(|device| device.id().ok());

    let devices = host
        .output_devices()
        .map_err(|e| format!("Failed to enumerate output devices: {e}"))?;
    // Collect first: same macOS iterator-stability workaround as
    // get_audio_devices.
    let device_vec: Vec<_> = devices.collect();

    let mut output_devices = Vec::new();
    for device in device_vec {
        let Some((name, device_id, display_info)) = get_device_info(&device) else {
            continue;
        };
        let is_default = match (&device_id, &default_output_id) {
            (Some(id), Some(default_id)) => id == &default_id.to_string(),
            _ => false,
        };
        let default_config = device.default_output_config().ok().map(|cfg| AudioConfig {
            sample_rate: cfg.sample_rate(),
            channels: cfg.channels(),
            buffer_size: None,
            sample_format: format_to_string(cfg.sample_format()),
        });
        let available_sample_rates = default_config
            .as_ref()
            .map(|config| vec![config.sample_rate])
            .unwrap_or_default();
        output_devices.push(AudioDevice {
            device_id,
            name,
            display_info,
            is_input: false,
            is_default,
            supported_configs: Vec::new(),
            default_config,
            available_sample_rates,
        });
    }

    #[cfg(target_os = "linux")]
    let output_devices = deduplicate_linux_devices(output_devices)?;
    #[cfg(target_os = "windows")]
    let output_devices = strip_duplicate_prefixes_windows(output_devices);

    Ok(output_devices)
}

/// Fast input-only enumeration; the input twin of
/// [`list_output_devices`] with the same contract (identity + default
/// config only, no supported-config synthesis).
///
/// # Errors
/// Returns an error if input devices cannot be enumerated at all.
pub fn list_input_devices() -> Result<Vec<AudioDevice>, String> {
    #[cfg(target_os = "linux")]
    super::alsa_error_handler::install_alsa_error_handler();
    let host = cpal::default_host();
    let default_input_id = host
        .default_input_device()
        .and_then(|device| device.id().ok());

    let devices = host
        .input_devices()
        .map_err(|e| format!("Failed to enumerate input devices: {e}"))?;
    let device_vec: Vec<_> = devices.collect();

    let mut input_devices = Vec::new();
    for device in device_vec {
        let Some((name, device_id, display_info)) = get_device_info(&device) else {
            continue;
        };
        let is_default = match (&device_id, &default_input_id) {
            (Some(id), Some(default_id)) => id == &default_id.to_string(),
            _ => false,
        };
        let default_config = device.default_input_config().ok().map(|cfg| AudioConfig {
            sample_rate: cfg.sample_rate(),
            channels: cfg.channels(),
            buffer_size: None,
            sample_format: format_to_string(cfg.sample_format()),
        });
        let available_sample_rates = default_config
            .as_ref()
            .map(|config| vec![config.sample_rate])
            .unwrap_or_default();
        input_devices.push(AudioDevice {
            device_id,
            name,
            display_info,
            is_input: true,
            is_default,
            supported_configs: Vec::new(),
            default_config,
            available_sample_rates,
        });
    }

    #[cfg(target_os = "linux")]
    let input_devices = deduplicate_linux_devices(input_devices)?;
    #[cfg(target_os = "windows")]
    let input_devices = strip_duplicate_prefixes_windows(input_devices);

    Ok(input_devices)
}

/// Get supported sample rates for a specific output device
///
/// # Arguments
/// * `device_identifier` - Device ID or name. If None, uses default output device.
///
/// # Returns
/// Sorted Vec of supported sample rates, or None if device not found
#[must_use]
pub fn get_device_supported_sample_rates(device_identifier: Option<&str>) -> Option<Vec<u32>> {
    let host = cpal::default_host();

    // Find the device
    let device = if let Some(identifier) = device_identifier {
        // Look for specific device by ID or name
        host.output_devices()
            .ok()?
            .find(|d| device_matches_str(d, identifier))
    } else {
        // Use default device
        host.default_output_device()
    }?;

    // Collect supported sample rates from all configurations
    let mut sample_rates = std::collections::HashSet::new();
    if let Ok(configs) = device.supported_output_configs() {
        for config in configs {
            sample_rates.insert(config.min_sample_rate());
            sample_rates.insert(config.max_sample_rate());
            // Add common rates if in range
            for &rate in &[44100u32, 48000, 88200, 96000, 176_400, 192_000] {
                if rate >= config.min_sample_rate() && rate <= config.max_sample_rate() {
                    sample_rates.insert(rate);
                }
            }
        }
    }

    if sample_rates.is_empty() {
        return None;
    }

    let mut rates: Vec<u32> = sample_rates.into_iter().collect();
    rates.sort_unstable();
    Some(rates)
}

/// Get the current (actual running) sample rate of an output device
///
/// Unlike `get_device_supported_sample_rates()` which returns what the device *claims* to support,
/// this returns the rate the device is actually running at via `default_output_config()`.
/// On macOS, the "supported" range may include rates the device won't switch to automatically,
/// so using the current rate and resampling is the correct approach.
///
/// # Arguments
/// * `device_identifier` - Device ID or name. If None, uses default output device.
///
/// # Returns
/// The device's current sample rate, or None if device not found
#[must_use]
pub fn get_device_current_sample_rate(device_identifier: Option<&str>) -> Option<u32> {
    let host = cpal::default_host();

    // Find the device
    let device = if let Some(identifier) = device_identifier {
        let devices = match host.output_devices() {
            Ok(d) => d,
            Err(e) => {
                crate::rate_limited_log!(
                    warn,
                    5,
                    "[AUDIO] Failed to enumerate output devices for sample rate query: {}",
                    e
                );
                return None;
            }
        };
        if let Some(d) = devices
            .into_iter()
            .find(|d| device_matches_str(d, identifier))
        {
            d
        } else {
            crate::rate_limited_log!(
                warn,
                5,
                "[AUDIO] Device '{}' not found for sample rate query",
                identifier
            );
            return None;
        }
    } else if let Some(d) = find_real_output_device(&host) {
        d
    } else {
        crate::rate_limited_log!(
            warn,
            5,
            "[AUDIO] No default output device available for sample rate query"
        );
        return None;
    };

    match device.default_output_config() {
        Ok(config) => {
            let rate = config.sample_rate();
            log::debug!("[AUDIO] Device sample rate query successful: {rate}Hz");
            Some(rate)
        }
        Err(e) => {
            crate::rate_limited_log!(
                warn,
                5,
                "[AUDIO] Failed to get default output config for sample rate: {}",
                e
            );
            None
        }
    }
}

/// Get the current audio configuration
///
/// # Errors
/// Returns an error if the shared audio state lock is poisoned.
pub fn get_audio_config(audio_state: &SharedAudioState) -> Result<AudioState, String> {
    let state = audio_state.lock().map_err(|e| {
        log::debug!("[AUDIO ERROR] Failed to lock audio state: {e}");
        format!("Failed to lock audio state: {e}")
    })?;
    Ok(state.clone())
}

/// Get detailed properties of a specific audio device
///
/// # Errors
/// Returns an error if enumeration fails or the requested device cannot be found.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Keep the public API accepting an owned cancellation handle for existing callers."
)]
pub fn get_device_properties(
    device_identifier: String,
    is_input: bool,
) -> Result<serde_json::Value, String> {
    let host = cpal::default_host();

    // Find the device by ID or name
    let device = if is_input {
        host.input_devices()
            .map_err(|e| format!("Failed to enumerate input devices: {e}"))?
            .find(|d| device_matches(d, &device_identifier))
    } else {
        host.output_devices()
            .map_err(|e| format!("Failed to enumerate output devices: {e}"))?
            .find(|d| device_matches(d, &device_identifier))
    };

    let device = device.ok_or_else(|| format!("Device '{device_identifier}' not found"))?;

    // Get display name from description
    let display_name = device
        .description()
        .map_or_else(|_| device_identifier.clone(), |d| d.name().to_string());

    // Get all supported configurations
    let mut properties = serde_json::json!({
        "name": display_name,
        "type": if is_input { "input" } else { "output" },
    });

    let mut config_ranges = Vec::new();
    if is_input {
        if let Ok(configs) = device.supported_input_configs() {
            for config in configs {
                config_ranges.push(serde_json::json!({
                    "min_sample_rate": config.min_sample_rate(),
                    "max_sample_rate": config.max_sample_rate(),
                    "channels": config.channels(),
                    "sample_format": format_to_string(config.sample_format()),
                    "buffer_size_range": match config.buffer_size() {
                        cpal::SupportedBufferSize::Range { min, max } => {
                            serde_json::json!({ "min": min, "max": max })
                        },
                        cpal::SupportedBufferSize::Unknown => serde_json::json!("unknown"),
                    },
                }));
            }
        }
    } else if let Ok(configs) = device.supported_output_configs() {
        for config in configs {
            config_ranges.push(serde_json::json!({
                "min_sample_rate": config.min_sample_rate(),
                "max_sample_rate": config.max_sample_rate(),
                "channels": config.channels(),
                "sample_format": format_to_string(config.sample_format()),
                "buffer_size_range": match config.buffer_size() {
                    cpal::SupportedBufferSize::Range { min, max } => {
                        serde_json::json!({ "min": min, "max": max })
                    },
                    cpal::SupportedBufferSize::Unknown => serde_json::json!("unknown"),
                },
            }));
        }
    }
    properties["supported_config_ranges"] = serde_json::json!(config_ranges);

    // Get default configuration
    if is_input {
        if let Ok(default_config) = device.default_input_config() {
            properties["default_config"] = serde_json::json!({
                "sample_rate": default_config.sample_rate(),
                "channels": default_config.channels(),
                "sample_format": format_to_string(default_config.sample_format()),
                "buffer_size": match default_config.buffer_size() {
                    cpal::SupportedBufferSize::Range { min, max } => {
                        serde_json::json!({ "min": min, "max": max })
                    },
                    cpal::SupportedBufferSize::Unknown => serde_json::json!("unknown"),
                },
            });
        }
    } else if let Ok(default_config) = device.default_output_config() {
        properties["default_config"] = serde_json::json!({
            "sample_rate": default_config.sample_rate(),
            "channels": default_config.channels(),
            "sample_format": format_to_string(default_config.sample_format()),
            "buffer_size": match default_config.buffer_size() {
                cpal::SupportedBufferSize::Range { min, max } => {
                    serde_json::json!({ "min": min, "max": max })
                },
                cpal::SupportedBufferSize::Unknown => serde_json::json!("unknown"),
            },
        });
    }

    Ok(properties)
}
