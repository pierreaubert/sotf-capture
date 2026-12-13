use super::filter::filter_sample_rates_by_bounds;
use super::get::get_host_for_device;
use super::is::is_asio_device;
#[cfg(all(target_os = "windows", feature = "asio"))]
use super::list::list_asio_devices;
#[cfg(not(all(target_os = "windows", feature = "asio")))]
use super::list::list_asio_devices;
use super::misc::build_sample_rate_candidates;
use super::misc::match_device_priority;
use super::misc::probe_channel_order;
use super::misc::summarize_available_device_names;
use super::strip::strip_asio_prefix;
#[cfg(target_os = "linux")]
use super::types::AudioDevice;

#[test]
fn multichannel_interface_advertises_its_real_stream_width_and_format() {
    use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfigRange};
    let range = SupportedStreamConfigRange::new(
        8,
        44_100,
        96_000,
        SupportedBufferSize::Unknown,
        SampleFormat::I24,
    );
    let (supported, selected, rates) = super::get::stream_configurations(&[range], None);
    assert_eq!(rates, [44_100, 48_000, 88_200, 96_000]);
    assert!(
        supported
            .iter()
            .all(|config| config.channels == 8 && config.sample_format == "i24")
    );
    let selected = selected.unwrap();
    assert_eq!((selected.channels, selected.sample_rate), (8, 48_000));
}

#[test]
fn virtual_device_requires_a_reported_default_before_selecting_its_width() {
    use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfigRange};
    let range = SupportedStreamConfigRange::new(
        64,
        1,
        u32::MAX,
        SupportedBufferSize::Unknown,
        SampleFormat::F32,
    );
    let (_, selected, rates) =
        super::get::stream_configurations(std::slice::from_ref(&range), None);
    assert!(selected.is_none());
    assert!(!rates.contains(&u32::MAX));
    let actual = cpal::SupportedStreamConfig::new(
        2,
        48_000,
        SupportedBufferSize::Unknown,
        SampleFormat::F32,
    );
    let (_, selected, _) = super::get::stream_configurations(&[range], Some(actual));
    assert_eq!(selected.unwrap().channels, 2);
}

#[test]
fn test_match_device_priority() {
    let devices = vec![
        ("id1".to_string(), "My Microphone".to_string()),
        ("id2".to_string(), "Built-in Microphone".to_string()),
        ("id3".to_string(), "Microphone (USB)".to_string()),
        ("id4".to_string(), "Speakers".to_string()),
    ];

    // 1. Exact ID
    assert_eq!(match_device_priority(&devices, "id2"), Some(1));

    // 2. Exact Name
    assert_eq!(match_device_priority(&devices, "Speakers"), Some(3));
    assert_eq!(match_device_priority(&devices, "speakers"), Some(3)); // Case insensitive

    // Substrings never authorize selecting a measurement route.
    assert_eq!(match_device_priority(&devices, "Microphone"), None);

    assert_eq!(match_device_priority(&devices, "Built-in"), None);
    assert_eq!(match_device_priority(&devices, "Micro"), None);
    assert_eq!(match_device_priority(&devices, "USB"), None);

    // Non-matching
    assert_eq!(match_device_priority(&devices, "Not Found"), None);
    let duplicates = vec![("id1".into(), "Mic".into()), ("id2".into(), "mic".into())];
    assert_eq!(match_device_priority(&duplicates, "MIC"), None);
    assert_eq!(match_device_priority(&duplicates, "id2"), Some(1));
}

#[test]
fn summarize_available_device_names_limits_long_lists() {
    let devices: Vec<(String, String)> = (0..20)
        .map(|i| (format!("id{i}"), format!("Device {i:02}")))
        .collect();

    let summary = summarize_available_device_names(&devices, 5);

    assert!(summary.contains("Device 00"));
    assert!(summary.contains("and 15 more"));
    assert!(!summary.contains("Device 19"));
}

#[test]
fn test_probe_channel_order_prefers_requested_then_default() {
    assert_eq!(probe_channel_order(6, 2), vec![6, 2]);
}

#[test]
fn test_probe_channel_order_deduplicates_matching_default() {
    assert_eq!(probe_channel_order(2, 2), vec![2]);
}

#[test]
fn test_build_sample_rate_candidates_deduplicates_and_keeps_requested_first() {
    assert_eq!(
        build_sample_rate_candidates(44_100, Some(48_000)),
        vec![44_100, 48_000, 96_000, 192_000]
    );
    assert_eq!(
        build_sample_rate_candidates(88_200, Some(176_400)),
        vec![88_200, 48_000, 44_100, 96_000, 192_000, 176_400]
    );
}

#[test]
fn test_filter_sample_rates_by_bounds_skips_unadvertised_rates() {
    let candidates = vec![44_100, 48_000, 88_200, 96_000, 192_000];
    let advertised = vec![(48_000, 96_000)];

    assert_eq!(
        filter_sample_rates_by_bounds(&candidates, &advertised),
        vec![48_000, 88_200, 96_000]
    );
}

#[cfg(target_os = "linux")]
fn make_device(name: &str) -> AudioDevice {
    AudioDevice {
        device_id: None,
        name: name.to_string(),
        display_info: None,
        is_input: false,
        is_default: false,
        supported_configs: vec![],
        default_config: None,
        available_sample_rates: vec![],
    }
}

#[test]
fn windows_complete_endpoint_names_and_ids_match_engine_selection() {
    let devices = vec![
        (
            "speaker-id".to_owned(),
            "Speakers (3- High Definition Audio Device)".to_owned(),
        ),
        (
            "cable-id".to_owned(),
            "Speakers (VB-Audio Virtual Cable)".to_owned(),
        ),
    ];
    assert_eq!(
        match_device_priority(&devices, "Speakers (3- High Definition Audio Device)"),
        Some(0)
    );
    assert_eq!(match_device_priority(&devices, "speaker-id"), Some(0));
    assert_eq!(
        match_device_priority(&devices, "3- High Definition Audio Device"),
        None
    );
    let names: Vec<_> = devices.iter().map(|(_, name)| name.as_str()).collect();
    assert_eq!(
        super::resolve_windows_legacy_device_name(&names, "3- High Definition Audio Device"),
        Some(0)
    );
    assert_eq!(
        super::resolve_windows_legacy_device_name(&names, "High Definition"),
        None
    );
    assert_eq!(
        super::resolve_windows_legacy_device_name(&["Speakers (USB)", "Speakers (USB)"], "USB"),
        None
    );
    assert_eq!(
        super::resolve_windows_legacy_device_name(&["Speakers (USB)", "Headphones (Other)"], "USB"),
        None
    );
    assert_eq!(
        super::resolve_windows_legacy_device_name(
            &["Speakers (USB)", "Speakers (Other)", "USB"],
            "USB"
        ),
        None
    );
}

#[test]
fn test_is_asio_device() {
    assert!(is_asio_device("ASIO:Focusrite USB ASIO"));
    assert!(is_asio_device("ASIO:"));
    assert!(!is_asio_device("Focusrite USB ASIO"));
    assert!(!is_asio_device("Built-in Output"));
    assert!(!is_asio_device(""));
    assert!(!is_asio_device("ASI")); // too short
}

#[test]
fn asio_check_tolerates_unicode_identifiers() {
    // "ééé" is 6 bytes with char boundaries at 0, 2, 4, 6; slicing at
    // byte 5 (the ASIO prefix length) panicked instead of returning false.
    assert!(!is_asio_device("ééé"));
    assert_eq!(strip_asio_prefix("ééé"), "ééé");
    assert!(is_asio_device("ASIO:X"));
}

#[test]
fn u32_probe_silence_is_the_unsigned_midpoint() {
    // Unsigned PCM silence is 2^31; filling 0 plays -1.0 full-scale DC.
    assert_eq!(super::is::probe_silence_u32(), 2_147_483_648);
}

#[test]
fn test_is_asio_device_case_insensitive() {
    assert!(is_asio_device("asio:Focusrite"));
    assert!(is_asio_device("Asio:Focusrite"));
    assert!(is_asio_device("aSiO:Focusrite"));
}

#[test]
fn test_strip_asio_prefix() {
    assert_eq!(
        strip_asio_prefix("ASIO:Focusrite USB ASIO"),
        "Focusrite USB ASIO"
    );
    assert_eq!(strip_asio_prefix("ASIO:"), "");
    assert_eq!(strip_asio_prefix("Focusrite"), "Focusrite");
    assert_eq!(strip_asio_prefix(""), "");
}

#[test]
fn test_strip_asio_prefix_case_insensitive() {
    assert_eq!(strip_asio_prefix("asio:MyDevice"), "MyDevice");
    assert_eq!(strip_asio_prefix("Asio:MyDevice"), "MyDevice");
}

#[test]
fn test_get_host_for_device_default_without_asio_prefix() {
    // Without ASIO prefix, should return default host (never panics)
    let _host = get_host_for_device(None);
    let _host = get_host_for_device(Some("Built-in Output"));
    let _host = get_host_for_device(Some("Focusrite USB ASIO"));
}

#[test]
fn test_list_asio_devices_returns_vec() {
    // On non-Windows or without ASIO feature, returns empty vec
    let devices = list_asio_devices();
    #[cfg(not(all(target_os = "windows", feature = "asio")))]
    assert_eq!(devices, [] as [std::string::String; 0]);
    let _ = devices;
}

#[cfg(target_os = "linux")]
use super::types::merge_linux_device_groups;

#[cfg(target_os = "linux")]
#[test]
fn merge_linux_device_groups_rejects_missing_key() {
    let mut groups = std::collections::BTreeMap::new();
    groups.insert("card0".to_string(), vec![make_device("hw:0,0")]);
    let key_order = vec!["card0".to_string(), "missing".to_string()];
    let result = merge_linux_device_groups(&key_order, groups);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("group key missing"));
}

#[cfg(target_os = "linux")]
#[test]
fn merge_linux_device_groups_rejects_empty_group() {
    let mut groups = std::collections::BTreeMap::new();
    groups.insert("card0".to_string(), vec![]);
    let key_order = vec!["card0".to_string()];
    let result = merge_linux_device_groups(&key_order, groups);
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("empty group"));
}

#[cfg(target_os = "linux")]
fn make_device_with(
    name: &str,
    device_id: Option<&str>,
    channels: u16,
    is_default: bool,
) -> AudioDevice {
    let mut device = make_device(name);
    device.device_id = device_id.map(str::to_string);
    device.is_default = is_default;
    device.default_config = Some(super::types::AudioConfig {
        channels,
        sample_rate: 48_000,
        buffer_size: None,
        sample_format: "f32".to_string(),
    });
    device
}

#[cfg(target_os = "linux")]
#[test]
fn hw_channel_override_only_applies_to_conversion_wrappers() {
    // front: wins the group but cannot channel-convert; advertising the
    // hw sibling's 8 channels on the stereo-defined front PCM is wrong.
    let front = make_device_with("Front", Some("alsa:front:CARD=PCH,DEV=0"), 2, false);
    let hw = make_device_with("HW", Some("alsa:hw:CARD=PCH,DEV=0"), 8, false);
    let mut groups = std::collections::BTreeMap::new();
    groups.insert("PCH:0".to_string(), vec![front, hw]);
    let merged = merge_linux_device_groups(&["PCH:0".to_string()], groups).unwrap();
    assert_eq!(merged[0].default_config.as_ref().unwrap().channels, 2);
}

#[cfg(target_os = "linux")]
#[test]
fn representative_selection_is_lexicographic_by_role() {
    // Additive scoring let a wide default sysdefault (rank 4: 400+50+64)
    // beat a narrow plughw (rank 5: 500+0+2); role must dominate.
    let plughw = make_device_with("Plug", Some("alsa:plughw:CARD=PCH,DEV=0"), 2, false);
    let sysdefault = make_device_with("Sys", Some("alsa:sysdefault:CARD=PCH,DEV=0"), 64, true);
    let mut groups = std::collections::BTreeMap::new();
    groups.insert("PCH:0".to_string(), vec![sysdefault, plughw]);
    let merged = merge_linux_device_groups(&["PCH:0".to_string()], groups).unwrap();
    assert_eq!(merged[0].name, "Plug");
}

#[cfg(target_os = "linux")]
#[test]
fn linux_exact_name_resolution_stays_within_one_card() {
    use super::find::resolve_linux_exact_name;
    // Two physical cards sharing a display name are ambiguous, even
    // though both aliases have the same top PCM role.
    let two_cards = vec![
        (
            "alsa:plughw:CARD=A,DEV=0".to_string(),
            "USB Audio".to_string(),
        ),
        (
            "alsa:plughw:CARD=B,DEV=0".to_string(),
            "USB Audio".to_string(),
        ),
    ];
    assert_eq!(resolve_linux_exact_name(&two_cards, "USB Audio"), None);
    // Aliases of one card resolve to the unique best role (plughw).
    let one_card = vec![
        ("alsa:hw:CARD=A,DEV=0".to_string(), "USB Audio".to_string()),
        (
            "alsa:plughw:CARD=A,DEV=0".to_string(),
            "USB Audio".to_string(),
        ),
    ];
    assert_eq!(resolve_linux_exact_name(&one_card, "USB Audio"), Some(1));
    // A role tie within one card (front vs surround51, both rank 3)
    // must not resolve by enumeration order.
    let tied = vec![
        (
            "alsa:front:CARD=A,DEV=0".to_string(),
            "USB Audio".to_string(),
        ),
        (
            "alsa:surround51:CARD=A,DEV=0".to_string(),
            "USB Audio".to_string(),
        ),
    ];
    assert_eq!(resolve_linux_exact_name(&tied, "USB Audio"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn alsa_card_dev_key_groups_name_and_number_spellings() {
    use super::types::{alsa_card_dev_key, parse_alsa_cards};
    let cards = parse_alsa_cards(
        " 0 [Audio          ]: USB-Audio - USB Audio\n 1 [NVidia         ]: HDA-Intel - HDA NVidia\n",
    );
    // Same physical output under both cpal spellings -> one key.
    assert_eq!(
        alsa_card_dev_key("alsa:plughw:CARD=Audio,DEV=3", &cards),
        Some("Audio:3".to_string())
    );
    assert_eq!(
        alsa_card_dev_key("alsa:plughw:CARD=0,DEV=3", &cards),
        Some("Audio:3".to_string())
    );
    // Different DEV on the same card -> different keys.
    assert_eq!(
        alsa_card_dev_key("alsa:hw:CARD=NVidia,DEV=9", &cards),
        Some("NVidia:9".to_string())
    );
    assert_eq!(
        alsa_card_dev_key("hw:1,9", &cards),
        Some("NVidia:9".to_string())
    );
    // Non-card PCMs have no card key.
    assert_eq!(alsa_card_dev_key("alsa:pipewire", &cards), None);
    assert_eq!(alsa_card_dev_key("alsa:default", &cards), None);
}
