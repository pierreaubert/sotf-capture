use super::channel_mapping::ChannelMapping;
use super::speaker_configuration::SpeakerConfiguration;
use serde::{Deserialize, Serialize};

/// Playback device configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybackDeviceConfig {
    pub device_id: String,
    pub device_name: String,
    pub num_channels: usize,
    pub sample_rate: u32,
    pub available_sample_rates: Vec<u32>,
    pub speaker_configuration: SpeakerConfiguration,
    pub channel_mappings: Vec<ChannelMapping>,
}

impl Default for PlaybackDeviceConfig {
    fn default() -> Self {
        Self {
            device_id: String::new(),
            device_name: String::new(),
            num_channels: 2,
            sample_rate: 48000,
            available_sample_rates: vec![44100, 48000, 88200, 96000, 176_400, 192_000],
            speaker_configuration: SpeakerConfiguration::Stereo,
            channel_mappings: vec![
                ChannelMapping::single(0, "L"),
                ChannelMapping::single(1, "R"),
            ],
        }
    }
}

impl PlaybackDeviceConfig {
    /// Calculate total number of interface channels from all speaker mappings
    ///
    /// `interface_channels` hold physical output indices, so the stream
    /// must be wide enough to address the highest one: mappings `[0]`
    /// and `[3]` need 4 channels, not the mapped-channel count of 2.
    #[must_use]
    pub fn total_interface_channels(&self) -> usize {
        self.channel_mappings
            .iter()
            .flat_map(|mapping| mapping.interface_channels.iter().copied())
            .max()
            .map_or(0, |highest| highest.saturating_add(1))
    }

    /// Update `num_channels` to match total interface channels
    pub fn sync_channel_count(&mut self) {
        self.num_channels = self.total_interface_channels();
    }
}
