use super::classify::{DeviceClass, classify_device};
#[cfg(target_os = "linux")]
use super::classify::{pcm_name_of, pcm_role_rank};
use super::misc::format_to_string;
use cpal::traits::DeviceTrait;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Represents information about an audio device
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevice {
    /// Stable device identifier (persists across reboots)
    pub device_id: Option<String>,
    /// Human-readable display name (from cpal description)
    pub name: String,
    /// Extended display info (manufacturer, interface type, etc.)
    pub display_info: Option<String>,
    pub is_input: bool,
    pub is_default: bool,
    pub supported_configs: Vec<AudioConfig>,
    pub default_config: Option<AudioConfig>,
    pub available_sample_rates: Vec<u32>, // List of available sample rates for user selection
}

impl AudioDevice {
    /// What this endpoint actually is (physical hardware, sound
    /// server, virtual/monitor, null). Computed from the name and
    /// stable id; see `classify` for the rules. Consumers must not
    /// treat every enumerated endpoint as interchangeable hardware.
    #[must_use]
    pub fn device_class(&self) -> DeviceClass {
        classify_device(&self.name, self.device_id.as_deref())
    }
}

/// Represents audio configuration parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub buffer_size: Option<u32>,
    pub sample_format: String, // "f32", "i16", "u16"
}

/// State for storing the currently selected audio configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AudioState {
    /// Selected input device ID (stable across reboots)
    /// Falls back to name matching for legacy saved states
    pub selected_input_device: Option<String>,
    /// Selected output device ID (stable across reboots)
    /// Falls back to name matching for legacy saved states
    pub selected_output_device: Option<String>,
    pub input_config: Option<AudioConfig>,
    pub output_config: Option<AudioConfig>,
}

pub type SharedAudioState = Arc<Mutex<AudioState>>;

/// Set the configuration for an audio device
///
/// # Errors
/// Returns an error for missing devices, unsupported configurations, enumeration failures, or a poisoned state lock.
pub fn set_audio_device(
    device_identifier: String,
    is_input: bool,
    config: AudioConfig,
    audio_state: &SharedAudioState,
) -> Result<String, String> {
    let host = super::get::shared_host_for_device(Some(&device_identifier));
    let device = super::find::find_device(&host, &device_identifier, is_input)?;

    // Validate the configuration against device capabilities
    let config_valid = if is_input {
        match device.supported_input_configs() {
            Ok(configs) => {
                let mut valid = false;
                for supported_config in configs {
                    let sample_rate = config.sample_rate;
                    if supported_config.min_sample_rate() <= sample_rate
                        && supported_config.max_sample_rate() >= sample_rate
                        && supported_config.channels() >= config.channels
                        && format_to_string(supported_config.sample_format())
                            == config.sample_format
                    {
                        valid = true;
                        break;
                    }
                }
                valid
            }
            Err(e) => {
                return Err(format!("Failed to get input configs: {e}"));
            }
        }
    } else {
        match device.supported_output_configs() {
            Ok(configs) => {
                let mut valid = false;
                for supported_config in configs {
                    let sample_rate = config.sample_rate;
                    if supported_config.min_sample_rate() <= sample_rate
                        && supported_config.max_sample_rate() >= sample_rate
                        && supported_config.channels() >= config.channels
                        && format_to_string(supported_config.sample_format())
                            == config.sample_format
                    {
                        valid = true;
                        break;
                    }
                }
                valid
            }
            Err(e) => {
                return Err(format!("Failed to get output configs: {e}"));
            }
        }
    };

    if !config_valid {
        log::info!(
            "[AUDIO ERROR] Invalid configuration for device '{}': sample_rate={}, channels={}, format={}",
            device_identifier,
            config.sample_rate,
            config.channels,
            config.sample_format
        );
        return Err(format!(
            "Configuration not supported by device '{}': sample_rate={}, channels={}, format={}",
            device_identifier, config.sample_rate, config.channels, config.sample_format
        ));
    }

    let success_msg = format!(
        "Successfully configured {} device '{}' with sample_rate={}, channels={}, format={}",
        if is_input { "input" } else { "output" },
        device_identifier,
        config.sample_rate,
        config.channels,
        config.sample_format
    );

    // Get the device ID for persistence (preferred over name)
    let device_id_for_state = device
        .id()
        .ok()
        .map_or_else(|| device_identifier, |id| id.to_string());

    // Store the configuration in the application state
    let mut state = audio_state
        .lock()
        .map_err(|e| format!("Failed to lock audio state: {e}"))?;

    if is_input {
        state.selected_input_device = Some(device_id_for_state.clone());
        state.input_config = Some(config);
    } else {
        state.selected_output_device = Some(device_id_for_state.clone());
        state.output_config = Some(config);
    }

    Ok(success_msg)
}

/// Parse `/proc/asound/cards` content into a card-number -> card-name
/// map. Lines look like ` 0 [Audio          ]: USB-Audio - ...`.
#[cfg(target_os = "linux")]
pub(super) fn parse_alsa_cards(content: &str) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    for line in content.lines() {
        let Some(open) = line.find('[') else { continue };
        let Some(close) = line[open..].find(']') else {
            continue;
        };
        let number = line[..open].trim();
        let name = line[open + 1..open + close].trim();
        if !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()) && !name.is_empty() {
            map.insert(number.to_string(), name.to_string());
        }
    }
    map
}

#[cfg(target_os = "linux")]
fn alsa_card_number_to_name() -> std::collections::HashMap<String, String> {
    std::fs::read_to_string("/proc/asound/cards")
        .map(|content| parse_alsa_cards(&content))
        .unwrap_or_default()
}

/// First `,`/` `/`:`-separated token of an ALSA id segment, trimmed.
#[cfg(target_os = "linux")]
fn alsa_id_token(s: &str) -> &str {
    s.split([',', ' ', ':']).next().unwrap_or(s).trim()
}

/// Group key `<card>:<dev>` for an ALSA device id, resolving numeric
/// card references (`CARD=0`, `hw:0,3`) to card names so the two
/// enumeration spellings of one physical output group together,
/// while different DEV indices stay in separate groups.
#[cfg(target_os = "linux")]
pub(super) fn alsa_card_dev_key(
    source: &str,
    card_names: &std::collections::HashMap<String, String>,
) -> Option<String> {
    let resolve = |card: &str| -> String {
        card_names
            .get(card)
            .cloned()
            .unwrap_or_else(|| card.to_string())
    };
    if let Some(start) = source.find("CARD=") {
        let after = &source[start + 5..];
        let card = alsa_id_token(after);
        if card.is_empty() {
            return None;
        }
        let dev = source
            .find("DEV=")
            .map(|i| alsa_id_token(&source[i + 4..]))
            .filter(|d| !d.is_empty())
            .unwrap_or("0");
        return Some(format!("{}:{}", resolve(card), dev));
    }

    // Bare numeric forms: "hw:0,3", "plughw:1,9" (possibly behind a
    // cpal host prefix, "alsa:hw:0,3").
    for prefix in ["plughw:", "hw:"] {
        if let Some(pos) = source.find(prefix) {
            let rest = &source[pos + prefix.len()..];
            let mut parts = rest.split([',', ' ']);
            let card = parts.next().unwrap_or("").trim();
            if card.is_empty() || !card.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            let dev = parts.next().unwrap_or("0").trim();
            return Some(format!("{}:{}", resolve(card), dev));
        }
    }
    None
}

/// Deduplicate Linux ALSA device nodes that map to the same physical hardware.
///
/// On ALSA, a single sound card (e.g. "HDA Intel PCH") appears as many device nodes:
///   - "front:CARD=PCH,DEV=0"
///   - "surround51:CARD=PCH,DEV=0"
///   - "surround71:CARD=PCH,DEV=0"
///   - "sysdefault:CARD=PCH"
///   - "default:CARD=PCH"
///   - "hw:CARD=PCH,DEV=0"
///   - "plughw:CARD=PCH,DEV=0"
///   - etc.
///
/// We group by the CARD name and keep one representative PCM per card,
/// chosen by PCM role (conversion-friendly PCMs first). Capabilities
/// are *not* merged across variants: merging made the representative
/// advertise channel counts and sample rates that belong to a
/// different PCM than the one selection by name/id would open, which
/// is how the UI could promise formats the opened PCM rejects
/// (sotf#247). The representative keeps exactly its own configs; its
/// stable id is the PCM that actually provides them.
#[cfg(target_os = "linux")]
pub(super) fn deduplicate_linux_devices(
    devices: Vec<AudioDevice>,
) -> Result<Vec<AudioDevice>, String> {
    use std::collections::BTreeMap;

    if devices.is_empty() {
        return Ok(devices);
    }

    // cpal enumerates each card twice: once by name (CARD=Audio) and
    // once by number (CARD=0). Resolve numbers to names through
    // /proc/asound/cards so both spellings land in one group. The
    // group key includes the DEV index: DEV=0..3 on one card are
    // distinct physical outputs (S/PDIF, headphones, speakers) and
    // must stay separately selectable.
    let card_names = alsa_card_number_to_name();

    let extract_card_key = |device: &AudioDevice| -> String {
        let source = device.device_id.as_deref().unwrap_or(&device.name);
        alsa_card_dev_key(source, &card_names).unwrap_or_else(|| device.name.clone())
    };

    // Group devices by card+dev key, preserving insertion order
    let mut groups: BTreeMap<String, Vec<AudioDevice>> = BTreeMap::new();
    let mut key_order: Vec<String> = Vec::new();

    for device in devices {
        let key = extract_card_key(&device);
        if !groups.contains_key(&key) {
            key_order.push(key.clone());
        }
        groups.entry(key).or_default().push(device);
    }

    let representatives = merge_linux_device_groups(&key_order, groups)?;
    Ok(merge_same_name_card_devices(representatives, &card_names))
}

/// Second dedup pass: one physical connector can appear under PCM
/// spellings whose DEV indices mean different things — e.g. an HDMI
/// port as `plughw:CARD=1,DEV=3` (ALSA device number, stereo default)
/// and `hdmi:CARD=NVidia,DEV=0` (HDMI port index, 8-channel). The
/// card+dev grouping cannot see they are the same connector; the
/// identical display name on the same resolved card can. Keep the
/// wider PCM so multichannel capability is not lost.
#[cfg(target_os = "linux")]
fn merge_same_name_card_devices(
    devices: Vec<AudioDevice>,
    card_names: &std::collections::HashMap<String, String>,
) -> Vec<AudioDevice> {
    let mut result: Vec<AudioDevice> = Vec::with_capacity(devices.len());
    for device in devices {
        let card = device
            .device_id
            .as_deref()
            .and_then(|id| alsa_card_dev_key(id, card_names))
            .map(|key| key.split(':').next().unwrap_or("").to_string());
        let existing = card.as_deref().and_then(|card| {
            result.iter_mut().find(|d| {
                d.name == device.name
                    && d.device_id
                        .as_deref()
                        .and_then(|id| alsa_card_dev_key(id, card_names))
                        .is_some_and(|key| key.split(':').next() == Some(card))
            })
        });
        match existing {
            Some(slot) => {
                let own_channels =
                    |d: &AudioDevice| d.default_config.as_ref().map_or(0, |c| c.channels);
                // Keep the wider PCM; ties keep the first (already
                // role-ranked by the primary grouping).
                if own_channels(&device) > own_channels(slot) {
                    let is_default = slot.is_default || device.is_default;
                    *slot = device;
                    slot.is_default = is_default;
                } else if device.is_default {
                    slot.is_default = true;
                }
            }
            None => result.push(device),
        }
    }
    result
}

#[cfg(target_os = "linux")]
pub(crate) fn merge_linux_device_groups(
    key_order: &[String],
    mut groups: std::collections::BTreeMap<String, Vec<AudioDevice>>,
) -> Result<Vec<AudioDevice>, String> {
    let mut result = Vec::new();

    for key in key_order {
        let group = groups
            .remove(key)
            .ok_or("internal error: group key missing")?;

        if group.len() <= 1 {
            if let Some(device) = group.into_iter().next() {
                result.push(device);
            } else {
                return Err("internal error: empty group".to_string());
            }
            continue;
        }

        // Pick the representative by PCM role: conversion-friendly
        // PCMs first (they resample/reformat in software and work
        // while a sound server owns the hardware), direct hardware
        // last. Ties break toward the cpal default, then widest
        // *own* default config. Capabilities are not merged across
        // variants (see the group doc comment).
        let best_idx = group
            .iter()
            .enumerate()
            .max_by_key(|(_, d)| {
                let ch = d
                    .default_config
                    .as_ref()
                    .map_or(0, |c| u32::from(c.channels));
                // Lexicographic: role first, then cpal default, then
                // widest own config. An additive score let a wide
                // default of a lower role tier outvote the role.
                (
                    pcm_role_rank(d.device_id.as_deref().unwrap_or(&d.name)),
                    d.is_default,
                    ch,
                )
            })
            .map_or(0, |(i, _)| i);

        let mut merged = group[best_idx].clone();

        // When a software conversion wrapper (e.g. `plughw:`) wins over direct
        // `hw:`, cpal's software-PCM fallback often probes stereo (2 ch) even
        // on 8/16/24-channel interfaces. Preserve the physical `hw:` sibling's
        // wider native channel count when available.
        let hw_channels = group
            .iter()
            .filter(|d| {
                let id = d
                    .device_id
                    .as_deref()
                    .unwrap_or(&d.name)
                    .to_ascii_lowercase();
                id.starts_with("alsa:hw:") || id.starts_with("hw:")
            })
            .filter_map(|d| d.default_config.as_ref().map(|c| c.channels))
            .max();
        // Only a software conversion wrapper can actually open wider
        // than its own probed default; stamping the hw width onto a
        // fixed-layout PCM (front:, surround51:, ...) advertises a
        // channel count that PCM cannot open.
        let representative_pcm = pcm_name_of(merged.device_id.as_deref().unwrap_or(&merged.name));
        if matches!(representative_pcm.as_str(), "plughw" | "plug")
            && let (Some(hw_ch), Some(cfg)) = (hw_channels, merged.default_config.as_mut())
            && hw_ch > cfg.channels
        {
            cfg.channels = hw_ch;
        }

        // The default flag is a property of the card, not of one PCM
        // alias; keep it if any variant was the system default.
        if group.iter().any(|d| d.is_default) {
            merged.is_default = true;
        }

        let variant_count = group.len();
        log::info!(
            "[AUDIO] Grouped {} ALSA device nodes under '{}' (representative id: {:?})",
            variant_count,
            merged.name,
            merged.device_id,
        );

        result.push(merged);
    }

    Ok(result)
}
