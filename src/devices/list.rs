#[cfg(all(target_os = "windows", feature = "asio"))]
use super::misc::ASIO_DEVICE_PREFIX;
#[cfg(all(target_os = "windows", feature = "asio"))]
use cpal::traits::{DeviceTrait, HostTrait};

/// List ASIO devices available on the system.
///
/// Returns device names prefixed with "ASIO:" for use with `get_host_for_device`.
/// Returns an empty Vec if ASIO is not available.
#[cfg(all(target_os = "windows", feature = "asio"))]
#[must_use]
pub fn list_asio_devices() -> Vec<String> {
    match cpal::host_from_id(cpal::HostId::Asio) {
        Ok(host) => {
            let mut devices = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for list in [host.output_devices().ok(), host.input_devices().ok()] {
                if let Some(iter) = list {
                    for device in iter {
                        if let Ok(desc) = device.description() {
                            let label = format!("{}{}", ASIO_DEVICE_PREFIX, desc.name());
                            if seen.insert(label.clone()) {
                                devices.push(label);
                            }
                        }
                    }
                }
            }
            devices
        }
        Err(e) => {
            log::debug!("[AUDIO] ASIO not available: {e}");
            Vec::new()
        }
    }
}

/// List ASIO devices (stub when ASIO is not available).
#[cfg(not(all(target_os = "windows", feature = "asio")))]
#[must_use]
pub fn list_asio_devices() -> Vec<String> {
    Vec::new()
}
