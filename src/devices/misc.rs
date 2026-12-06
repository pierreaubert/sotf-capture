/// Helper function to convert cpal sample format to string
pub(super) fn format_to_string(format: cpal::SampleFormat) -> String {
    format.to_string()
}

/// ASIO device prefix. Device identifiers starting with "ASIO:" will use the
/// ASIO host instead of the default (WASAPI) host on Windows.
///
/// Example: "ASIO:Focusrite USB ASIO" selects the Focusrite ASIO driver.
pub const ASIO_DEVICE_PREFIX: &str = "ASIO:";

pub(super) fn probe_channel_order(requested_channels: usize, default_channels: u16) -> Vec<u16> {
    let requested = u16::try_from(requested_channels).ok().filter(|&ch| ch > 0);
    let mut order = Vec::new();

    if let Some(ch) = requested {
        order.push(ch);
    }
    if order.first().copied() != Some(default_channels) {
        order.push(default_channels);
    }

    order
}

pub(super) fn build_sample_rate_candidates(
    requested_rate: u32,
    device_default: Option<u32>,
) -> Vec<u32> {
    let mut candidates = vec![requested_rate];
    for rate in [48_000, 44_100, 96_000, 192_000] {
        if !candidates.contains(&rate) {
            candidates.push(rate);
        }
    }
    if let Some(rate) = device_default
        && !candidates.contains(&rate)
    {
        candidates.push(rate);
    }
    candidates
}

/// Match an exact ID or one unique case-insensitive device name.
///
/// Measurement routing must not depend on enumeration order or substrings.
pub(super) fn match_device_priority(
    devices: &[(String, String)],
    identifier: &str,
) -> Option<usize> {
    let ids: Vec<_> = devices
        .iter()
        .enumerate()
        .filter(|(_, (id, _))| id == identifier)
        .collect();
    if !ids.is_empty() {
        return (ids.len() == 1).then(|| ids[0].0);
    }
    let names: Vec<_> = devices
        .iter()
        .enumerate()
        .filter(|(_, (_, name))| name.eq_ignore_ascii_case(identifier))
        .collect();
    (names.len() == 1).then(|| names[0].0)
}

/// Resolve an old Windows shortened label to one unambiguous full name.
///
/// Older listings removed a shared prefix and outer parentheses. This accepts
/// only that exact old spelling when it identifies one endpoint in the supplied
/// same-direction list. A complete-name match always takes precedence.
#[must_use]
pub fn resolve_windows_legacy_device_name(names: &[&str], identifier: &str) -> Option<usize> {
    if names
        .iter()
        .any(|name| name.eq_ignore_ascii_case(identifier))
    {
        return None;
    }
    let parts = |name: &str| {
        let start = name.find('(')?;
        let end = name.rfind(')')?;
        let prefix = name[..start].trim();
        if prefix.is_empty() || start + 1 >= end {
            return None;
        }
        Some((
            prefix.to_uppercase(),
            name[start + 1..end].trim().to_string(),
        ))
    };
    let mut result = None;
    for (index, name) in names.iter().enumerate() {
        let Some((prefix, short)) = parts(name) else {
            continue;
        };
        if short != identifier {
            continue;
        }
        let repeated = names
            .iter()
            .filter(|other| parts(other).is_some_and(|(p, _)| p == prefix))
            .count()
            > 1;
        if repeated {
            if result.is_some() {
                return None;
            }
            result = Some(index);
        }
    }
    result
}

pub(super) fn summarize_available_device_names(
    device_info: &[(String, String)],
    limit: usize,
) -> String {
    let mut names: Vec<String> = device_info
        .iter()
        .filter_map(|(_, name)| {
            let trimmed = name.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        })
        .collect();
    names.sort();
    names.dedup();

    let shown: Vec<&str> = names.iter().take(limit).map(String::as_str).collect();
    if names.len() > limit {
        format!(
            "{} ... and {} more",
            shown.join(", "),
            names.len().saturating_sub(limit)
        )
    } else {
        shown.join(", ")
    }
}
