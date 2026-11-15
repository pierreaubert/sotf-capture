//! Endpoint classification for Linux device robustness (sotf#247, #258).
//!
//! ALSA enumeration mixes physical hardware PCMs with software PCMs
//! provided by sound servers and plugins (`pipewire`, `pulse`, `null`,
//! `dmix`, `.monitor` sources, user loopbacks). Treating all of them as
//! interchangeable "devices" is how a daemon ends up playing into the
//! sample discarder or capturing a microphone while believing it taps
//! the system mix. Every consumer that needs to reason about *what an
//! endpoint is* should go through this classifier instead of matching
//! display names ad hoc.
//!
//! Classification is by meaning (PCM name, display name, capability
//! signature) and fails closed: anything that plausibly belongs to a
//! non-physical class is classified as such, including names this
//! module does not enumerate explicitly (synonyms like "virtual sink"
//! or "loopback" in any position).

use serde::{Deserialize, Serialize};

/// What an enumerated audio endpoint actually is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    /// Real hardware (or a `plughw:` conversion layer in front of it).
    #[default]
    Physical,
    /// A sound-server endpoint (PipeWire/PulseAudio PCM, the ALSA
    /// `default` PCM when a server owns it). Real audio, but channel
    /// counts/rates are negotiated by the server, not the hardware.
    Server,
    /// A virtual/loopback/monitor endpoint created in software
    /// (monitor sources, loopback sinks, virtual cables, SotF's own
    /// systemwide sink). Never a physical output; the correct capture
    /// source for system audio.
    Virtual,
    /// A null/discarder endpoint: accepts and drops everything, has
    /// no clock. Playing into it is silence with a success report.
    Null,
}

impl DeviceClass {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Physical => "physical",
            Self::Server => "server",
            Self::Virtual => "virtual",
            Self::Null => "null",
        }
    }

    /// Whether this endpoint may be used as the *physical* output
    /// (the device that ultimately makes sound in the room).
    #[must_use]
    pub fn is_physical_output_candidate(self) -> bool {
        matches!(self, Self::Physical | Self::Server)
    }

    /// Whether capturing from this endpoint means capturing what the
    /// system is playing (as opposed to a microphone in the room).
    #[must_use]
    pub fn is_system_audio_capture(self) -> bool {
        matches!(self, Self::Virtual)
    }
}

const NULL_MARKERS: &[&str] = &[
    "discard all samples",
    "generate zero",
    "null sink",
    "dummy output",
    "dummy device",
];

const VIRTUAL_MARKERS: &[&str] = &[
    "virtual",
    "loopback",
    "monitor",
    "blackhole",
    "soundflower",
    "zoomaudio",
    "zoom audio",
    "background music",
    "audio bridge",
    "easyeffects",
    "easy effects",
    "camilladsp",
    "sotf",
];

const SERVER_MARKERS: &[&str] = &["pipewire", "pulseaudio", "pulse", "media server"];

/// ALSA PCM names (the part before `:` in a PCM id, or the whole id)
/// that are software PCMs rather than hardware.
fn pcm_name_class(pcm: &str) -> Option<DeviceClass> {
    match pcm {
        "null" => Some(DeviceClass::Null),
        "pipewire" | "pulse" | "default" => Some(DeviceClass::Server),
        _ => None,
    }
}

/// Extract the PCM name from a cpal ALSA device id string.
///
/// cpal device ids render like `alsa:hw:CARD=PCH,DEV=0` (host prefix
/// plus PCM name), and older persisted ids may be the bare PCM name
/// (`pipewire`, `hw:0,0`). Returns the PCM name segment, lowercased.
fn pcm_name_of(device_id: &str) -> String {
    let mut rest = device_id;
    // cpal renders ids as "<host>:<pcm id>" (e.g. "ALSA:hw:CARD=PCH").
    // Strip exactly that host segment; a bare PCM reference like
    // "hw:0,0" must keep its own first segment as the PCM name.
    if let Some((host, tail)) = rest.split_once(':')
        && host.eq_ignore_ascii_case("alsa")
        && !tail.is_empty()
    {
        rest = tail;
    }
    rest.split([':', ','])
        .next()
        .unwrap_or(rest)
        .trim()
        .to_lowercase()
}

/// Classify an endpoint from its display name and (when available) its
/// stable device id. Pure and allocation-light; unit-tested against
/// the strings real Linux systems produce.
#[must_use]
pub fn classify_device(name: &str, device_id: Option<&str>) -> DeviceClass {
    let lower_name = name.to_lowercase();

    if NULL_MARKERS.iter().any(|m| lower_name.contains(m)) {
        return DeviceClass::Null;
    }
    if let Some(id) = device_id
        && let Some(class) = pcm_name_class(&pcm_name_of(id))
    {
        // A server PCM whose display name says monitor/virtual is a
        // virtual endpoint *on* the server (e.g. a monitor source
        // reached through the pipewire PCM); the name wins for those.
        if class == DeviceClass::Server && VIRTUAL_MARKERS.iter().any(|m| lower_name.contains(m)) {
            return DeviceClass::Virtual;
        }
        return class;
    }
    if VIRTUAL_MARKERS.iter().any(|m| lower_name.contains(m)) {
        return DeviceClass::Virtual;
    }
    if SERVER_MARKERS.iter().any(|m| lower_name.contains(m)) || lower_name == "default audio device"
    {
        return DeviceClass::Server;
    }
    DeviceClass::Physical
}

/// True when the enumerated capability ranges are a software PCM's
/// fiction rather than hardware truth: channel counts enumerated
/// contiguously from 1 (cpal expands a plugin PCM's min..=64 into one
/// range per count) or sample rates beyond any physical device
/// (plugin PCMs report up to `u32::MAX`).
///
/// When this holds, the only meaningful stream width is the device's
/// default config; an enumerated maximum must never drive channel
/// counts (that is the #258 / 2-to-64-channel failure mode).
#[must_use]
pub fn has_software_pcm_signature(channel_counts: &[u16], max_sample_rate: u32) -> bool {
    if max_sample_rate > 768_000 {
        return true;
    }
    let mut distinct: Vec<u16> = channel_counts.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    distinct.len() >= 8 && distinct[..8] == [1, 2, 3, 4, 5, 6, 7, 8]
}

/// Clamp an enumerated sample rate to the range real hardware and
/// servers actually use, for display and negotiation. Rates outside
/// 8 kHz..=768 kHz come from software PCMs advertising `1..=u32::MAX`.
#[must_use]
pub fn is_plausible_sample_rate(rate: u32) -> bool {
    (8_000..=768_000).contains(&rate)
}

/// Preference rank of an ALSA PCM as the representative of its card
/// (higher is a better default choice). Conversion-friendly PCMs win:
/// they accept resampling/reformatting in software, where direct
/// `hw:` accepts only the hardware's native formats — and is busy
/// whenever a sound server owns the device.
#[must_use]
pub fn pcm_role_rank(device_id: &str) -> u32 {
    match pcm_name_of(device_id).as_str() {
        "default" => 6,
        "plughw" | "plug" => 5,
        "sysdefault" => 4,
        "front" | "surround21" | "surround40" | "surround41" | "surround50" | "surround51"
        | "surround71" | "center_lfe" | "rear" | "side" | "hdmi" | "iec958" | "spdif" => 3,
        "hw" => 2,
        "dmix" | "dsnoop" => 1,
        _ => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_real_linux_endpoint_names() {
        // Strings captured from a PipeWire desktop (investigation host).
        assert_eq!(
            classify_device(
                "Discard all samples (playback) or generate zero samples (capture)",
                Some("alsa:null"),
            ),
            DeviceClass::Null
        );
        assert_eq!(
            classify_device("PipeWire Sound Server", Some("alsa:pipewire")),
            DeviceClass::Server
        );
        assert_eq!(
            classify_device(
                "Default ALSA Output (currently PipeWire Media Server)",
                Some("alsa:default"),
            ),
            DeviceClass::Server
        );
        assert_eq!(
            classify_device("Default Audio Device", None),
            DeviceClass::Server
        );
        assert_eq!(
            classify_device("USB Audio, USB Audio", Some("alsa:hw:CARD=Audio,DEV=0")),
            DeviceClass::Physical
        );
        assert_eq!(
            classify_device("HDA NVidia, HDMI 0", Some("alsa:hdmi:CARD=NVidia,DEV=0")),
            DeviceClass::Physical
        );
        assert_eq!(
            classify_device("Monitor of USB Audio Speakers", Some("alsa:pulse")),
            DeviceClass::Virtual
        );
        assert_eq!(classify_device("SotF Virtual", None), DeviceClass::Virtual);
        assert_eq!(
            classify_device("RE Motu Ul5 Channel Remapper For CamillaDSP", None),
            DeviceClass::Virtual
        );
    }

    #[test]
    fn classifies_unlisted_synonyms_as_virtual() {
        // Not in any marker list verbatim; must still fail closed.
        assert_eq!(
            classify_device("My Virtual Loopback Sink (PipeWire)", None),
            DeviceClass::Virtual
        );
        assert_eq!(
            classify_device("Loopback Audio", None),
            DeviceClass::Virtual
        );
        assert_eq!(
            classify_device("BlackHole 16ch", None),
            DeviceClass::Virtual
        );
    }

    #[test]
    fn pcm_name_parsing() {
        assert_eq!(pcm_name_of("alsa:hw:CARD=PCH,DEV=0"), "hw");
        assert_eq!(pcm_name_of("hw:0,0"), "hw");
        assert_eq!(pcm_name_of("alsa:pipewire"), "pipewire");
        assert_eq!(pcm_name_of("pipewire"), "pipewire");
        assert_eq!(pcm_name_of("alsa:null"), "null");
        assert_eq!(pcm_name_of("surround51:CARD=PCH,DEV=0"), "surround51");
    }

    #[test]
    fn software_pcm_signature() {
        // Plugin PCM: every count from 1, absurd rate ceiling.
        let contiguous: Vec<u16> = (1..=64).collect();
        assert!(has_software_pcm_signature(&contiguous, 384_000));
        assert!(has_software_pcm_signature(&[2], u32::MAX));
        // Physical interfaces: few discrete counts, sane rates.
        assert!(!has_software_pcm_signature(&[2], 192_000));
        assert!(!has_software_pcm_signature(&[8, 16, 24], 192_000));
        assert!(!has_software_pcm_signature(&[64], 768_000));
    }
}
