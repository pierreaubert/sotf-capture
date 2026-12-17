use serde::{Deserialize, Serialize};

/// Speaker configuration presets
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeakerConfiguration {
    Stereo,       // 2.0
    Stereo21,     // 2.1
    Stereo22,     // 2.2 (L + R + Sub1 + Sub2)
    Surround50,   // 5.0
    Surround51,   // 5.1
    Surround71,   // 7.1
    Surround91,   // 9.1
    Immersive512, // 5.1.2
    Immersive514, // 5.1.4
    Immersive712, // 7.1.2
    Immersive714, // 7.1.4
    Immersive912, // 9.1.2
    Immersive914, // 9.1.4
    Immersive916, // 9.1.6
    Custom,       // User-defined
}

impl SpeakerConfiguration {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            SpeakerConfiguration::Stereo => "2.0",
            SpeakerConfiguration::Stereo21 => "2.1",
            SpeakerConfiguration::Stereo22 => "2.2",
            SpeakerConfiguration::Surround50 => "5.0",
            SpeakerConfiguration::Surround51 => "5.1",
            SpeakerConfiguration::Surround71 => "7.1",
            SpeakerConfiguration::Surround91 => "9.1",
            SpeakerConfiguration::Immersive512 => "5.1.2",
            SpeakerConfiguration::Immersive514 => "5.1.4",
            SpeakerConfiguration::Immersive712 => "7.1.2",
            SpeakerConfiguration::Immersive714 => "7.1.4",
            SpeakerConfiguration::Immersive912 => "9.1.2",
            SpeakerConfiguration::Immersive914 => "9.1.4",
            SpeakerConfiguration::Immersive916 => "9.1.6",
            SpeakerConfiguration::Custom => "Custom",
        }
    }

    #[must_use]
    pub fn all() -> &'static [SpeakerConfiguration] {
        &[
            SpeakerConfiguration::Stereo,
            SpeakerConfiguration::Stereo21,
            SpeakerConfiguration::Stereo22,
            SpeakerConfiguration::Surround50,
            SpeakerConfiguration::Surround51,
            SpeakerConfiguration::Surround71,
            SpeakerConfiguration::Surround91,
            SpeakerConfiguration::Immersive512,
            SpeakerConfiguration::Immersive514,
            SpeakerConfiguration::Immersive712,
            SpeakerConfiguration::Immersive714,
            SpeakerConfiguration::Immersive912,
            SpeakerConfiguration::Immersive914,
            SpeakerConfiguration::Immersive916,
            SpeakerConfiguration::Custom,
        ]
    }

    /// Get the number of channels for this configuration
    #[must_use]
    pub fn channel_count(&self) -> usize {
        match self {
            SpeakerConfiguration::Stereo | SpeakerConfiguration::Custom => 2,
            SpeakerConfiguration::Stereo21 => 3,
            SpeakerConfiguration::Stereo22 => 4,
            SpeakerConfiguration::Surround50 => 5,
            SpeakerConfiguration::Surround51 => 6,
            SpeakerConfiguration::Surround71 | SpeakerConfiguration::Immersive512 => 8,
            SpeakerConfiguration::Surround91
            | SpeakerConfiguration::Immersive514
            | SpeakerConfiguration::Immersive712 => 10,
            SpeakerConfiguration::Immersive714 | SpeakerConfiguration::Immersive912 => 12,
            SpeakerConfiguration::Immersive914 => 14,
            SpeakerConfiguration::Immersive916 => 16,
        }
    }

    /// Get the default channel names for this configuration
    #[must_use]
    pub fn default_channel_names(&self) -> Vec<&'static str> {
        match self {
            SpeakerConfiguration::Stereo | SpeakerConfiguration::Custom => vec!["L", "R"],
            SpeakerConfiguration::Stereo21 => vec!["L", "R", "LFE"],
            SpeakerConfiguration::Stereo22 => vec!["L", "R", "Sub1", "Sub2"],
            SpeakerConfiguration::Surround50 => vec!["L", "R", "C", "SL", "SR"],
            SpeakerConfiguration::Surround51 => vec!["L", "R", "C", "LFE", "SL", "SR"],
            SpeakerConfiguration::Surround71 => vec!["L", "R", "C", "LFE", "SL", "SR", "BL", "BR"],
            SpeakerConfiguration::Surround91 => {
                vec!["L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "WL", "WR"]
            }
            SpeakerConfiguration::Immersive512 => {
                vec!["L", "R", "C", "LFE", "SL", "SR", "TFL", "TFR"]
            }
            SpeakerConfiguration::Immersive514 => {
                vec!["L", "R", "C", "LFE", "SL", "SR", "TFL", "TFR", "TBL", "TBR"]
            }
            SpeakerConfiguration::Immersive712 => {
                vec!["L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "TFL", "TFR"]
            }
            SpeakerConfiguration::Immersive714 => vec![
                "L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "TFL", "TFR", "TBL", "TBR",
            ],
            SpeakerConfiguration::Immersive912 => vec![
                "L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "WL", "WR", "TFL", "TFR",
            ],
            SpeakerConfiguration::Immersive914 => vec![
                "L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "WL", "WR", "TFL", "TFR", "TBL",
                "TBR",
            ],
            SpeakerConfiguration::Immersive916 => vec![
                "L", "R", "C", "LFE", "SL", "SR", "BL", "BR", "WL", "WR", "TFL", "TFR", "TML",
                "TMR", "TBL", "TBR",
            ],
        }
    }

    /// Try to detect configuration from channel count
    #[must_use]
    pub fn from_channel_count(count: usize) -> Self {
        match count {
            2 => SpeakerConfiguration::Stereo,
            3 => SpeakerConfiguration::Stereo21,
            4 => SpeakerConfiguration::Stereo22,
            5 => SpeakerConfiguration::Surround50,
            6 => SpeakerConfiguration::Surround51,
            8 => SpeakerConfiguration::Surround71,
            10 => SpeakerConfiguration::Surround91,
            // 7.1.4 and 9.1.2 both have 12 channels; like the equally
            // ambiguous 8/10 arms, resolve to a preset with the right
            // count instead of collapsing to Custom (2 channels).
            12 => SpeakerConfiguration::Immersive714,
            14 => SpeakerConfiguration::Immersive914,
            16 => SpeakerConfiguration::Immersive916,
            _ => SpeakerConfiguration::Custom,
        }
    }
}
