use serde::{Deserialize, Serialize};

/// Signal type for test signal generation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecordingSignalType {
    Sweep,
    SynchronizedSweep,
    WhiteNoise,
    PinkNoise,
    Mls,
    Dirac,
    /// Narrowband allpass probe for delay/gain detection (800-2000Hz)
    DelayProbe,
}

impl RecordingSignalType {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            RecordingSignalType::Sweep => "Sweep",
            RecordingSignalType::SynchronizedSweep => "Synchronized Sweep",
            RecordingSignalType::WhiteNoise => "White Noise",
            RecordingSignalType::PinkNoise => "Pink Noise",
            RecordingSignalType::Mls => "MLS",
            RecordingSignalType::Dirac => "Dirac",
            RecordingSignalType::DelayProbe => "Delay Probe",
        }
    }

    /// Signal types available for per-channel recording.
    /// `DelayProbe` is excluded here because it uses a separate multi-channel
    /// workflow (`probe_channel_delays`) rather than per-channel sweep recording.
    #[must_use]
    pub fn all() -> &'static [RecordingSignalType] {
        &[
            RecordingSignalType::Sweep,
            RecordingSignalType::SynchronizedSweep,
            RecordingSignalType::WhiteNoise,
            RecordingSignalType::PinkNoise,
            RecordingSignalType::Mls,
            RecordingSignalType::Dirac,
        ]
    }
}
