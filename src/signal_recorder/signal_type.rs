use std::str::FromStr;

/// Signal type for recording
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalType {
    Tone,
    TwoTone,
    Sweep,
    SynchronizedSweep,
    WhiteNoise,
    PinkNoise,
    MNoise,
    Mls,
    Dirac,
    Stipa,
}

impl SignalType {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tone => "tone",
            Self::TwoTone => "two-tone",
            Self::Sweep => "sweep",
            Self::SynchronizedSweep => "synchronized-sweep",
            Self::WhiteNoise => "white-noise",
            Self::PinkNoise => "pink-noise",
            Self::MNoise => "m-noise",
            Self::Mls => "mls",
            Self::Dirac => "dirac",
            Self::Stipa => "stipa",
        }
    }
}

impl FromStr for SignalType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "tone" => Ok(Self::Tone),
            "two-tone" | "twotone" => Ok(Self::TwoTone),
            "sweep" => Ok(Self::Sweep),
            "synchronized-sweep" | "synchronized_sweep" | "synchronizedsweep" | "sync-sweep"
            | "sync_sweep" => Ok(Self::SynchronizedSweep),
            "white-noise" | "white_noise" | "whitenoise" => Ok(Self::WhiteNoise),
            "pink-noise" | "pink_noise" | "pinknoise" => Ok(Self::PinkNoise),
            "m-noise" | "m_noise" | "mnoise" => Ok(Self::MNoise),
            "mls"
            | "maximum-length-sequence"
            | "maximum_length_sequence"
            | "maximumlengthsequence" => Ok(Self::Mls),
            "dirac" | "impulse" => Ok(Self::Dirac),
            "stipa" | "sti-pa" => Ok(Self::Stipa),
            _ => Err(format!("Unknown signal type: {s}")),
        }
    }
}
