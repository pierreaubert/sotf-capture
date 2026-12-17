use math_audio_dsp::signals::prepare_signal_for_playback;

/// Absolute sample magnitude at/above which a captured sample counts as
/// clipped. The output stage hard-clamps to ±1.0, so anything reaching
/// ±0.999 rode the limiter (matches the generator-side `clip()` semantics).
pub const CLIP_THRESHOLD: f32 = 0.999;

/// Overall clipped-sample percentage above which a capture gets a warning.
pub const CLIP_WARN_PERCENT: f32 = 0.1;

/// Per-block clipped-sample percentage above which a capture is refused,
/// mirroring REW's abort rule (>30% clipped samples in a block).
pub const CLIP_ABORT_BLOCK_PERCENT: f32 = 30.0;

/// Block length used by [`analyze_clipping`] for the per-block percentage
/// (≈43 ms at 48 kHz).
pub const CLIP_BLOCK_SAMPLES: usize = 2048;

/// Summary of clipping observed in a captured buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipStats {
    /// Number of samples with `|s| >= CLIP_THRESHOLD`.
    pub clipped_samples: usize,
    /// Clipped samples as a percentage of the whole buffer.
    pub clip_percent: f32,
    /// Highest clipped-sample percentage observed in any single
    /// [`CLIP_BLOCK_SAMPLES`]-sample block. Tail blocks shorter than
    /// `CLIP_BLOCK_SAMPLES / 4` are skipped — with a tiny denominator one
    /// clipped sample would otherwise trip the 30% abort rule.
    pub max_block_clip_percent: f32,
}

/// Count clipped samples in a captured buffer, overall and per block.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Clip counts are converted to f32 only to report percentages."
)]
pub fn analyze_clipping(samples: &[f32]) -> ClipStats {
    if samples.is_empty() {
        return ClipStats {
            clipped_samples: 0,
            clip_percent: 0.0,
            max_block_clip_percent: 0.0,
        };
    }

    let mut clipped_samples = 0_usize;
    let mut max_block_clip_percent = 0.0_f32;
    for block in samples.chunks(CLIP_BLOCK_SAMPLES) {
        let block_clipped = block.iter().filter(|s| s.abs() >= CLIP_THRESHOLD).count();
        clipped_samples += block_clipped;
        // Skip undersized tail blocks for the per-block percentage: with a
        // tiny denominator a handful of clipped samples (or even one) can
        // exceed the 30% hard-fail threshold, false-failing an otherwise
        // clean capture whose length happens to be ≡ small mod 2048.
        if block.len() < CLIP_BLOCK_SAMPLES / 4 {
            continue;
        }
        let block_percent = block_clipped as f32 / block.len() as f32 * 100.0;
        max_block_clip_percent = max_block_clip_percent.max(block_percent);
    }

    ClipStats {
        clipped_samples,
        clip_percent: clipped_samples as f32 / samples.len() as f32 * 100.0,
        max_block_clip_percent,
    }
}

/// Inspect a captured buffer for clipping: logs a warning once clipping
/// exceeds [`CLIP_WARN_PERCENT`] overall and returns `Err` when any block
/// exceeds [`CLIP_ABORT_BLOCK_PERCENT`] (REW's abort rule).
pub(super) fn check_capture_clipping(samples: &[f32], log_tag: &str) -> Result<(), String> {
    let stats = analyze_clipping(samples);
    if stats.max_block_clip_percent > CLIP_ABORT_BLOCK_PERCENT {
        return Err(format!(
            "[{log_tag}] Recording clipped hard: {:.1}% of samples at full scale in the worst block \
             ({} clipped samples, {:.2}% overall). Lower the output level or mic gain and re-run \
             the measurement.",
            stats.max_block_clip_percent, stats.clipped_samples, stats.clip_percent,
        ));
    }
    if stats.clip_percent > CLIP_WARN_PERCENT {
        log::warn!(
            "[{log_tag}] Recording clipped: {} samples at full scale ({:.2}% overall, worst block {:.1}%). \
             Consider lowering the output level or mic gain.",
            stats.clipped_samples,
            stats.clip_percent,
            stats.max_block_clip_percent,
        );
    }
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The nonnegative capture duration rounds up to whole frames for ring-buffer capacity."
)]
#[cfg(feature = "capture-io")]
pub(super) fn capture_capacity(
    sample_rate: u32,
    duration_secs: f64,
    extra_tail_secs: f64,
) -> usize {
    ((duration_secs + extra_tail_secs).max(1.0) * f64::from(sample_rate)).ceil() as usize
}

/// Wrap a low-level audio device/stream error with actionable guidance (C3).
///
/// cpal surfaces permission denials, busy devices and missing devices as
/// host-specific strings, so this classifies the error text and prepends
/// user-facing advice for the common failure modes. The original message is
/// always kept (appended in parentheses) for debugging; when no advice
/// applies, the result is just `"{context}: {err}"`, i.e. identical to the
/// previous formatting.
/// Whether a `PipeWire` server is detectable on this host. Split out
/// from the advice text so both wordings are unit-testable without
/// depending on the test machine's audio setup.
fn pipewire_active() -> bool {
    #[cfg(all(target_os = "linux", feature = "capture-io"))]
    {
        crate::devices::is_pipewire()
    }
    #[cfg(not(all(target_os = "linux", feature = "capture-io")))]
    {
        false
    }
}

/// Advice for a busy-device error. The overwhelmingly common Linux
/// case (#247): the user picked a direct ALSA hw: device, but
/// PipeWire/WirePlumber owns that hardware PCM, so the open is EBUSY
/// forever and closing "other apps" will never fix it — name the
/// actual remedy instead.
pub(super) fn busy_device_advice(pipewire_active: bool) -> &'static str {
    if pipewire_active {
        "The device is busy because PipeWire owns the hardware device. \
         Select the PipeWire (or PulseAudio/default) device instead of the \
         direct ALSA (hw:) device, then try again."
    } else {
        "The device is busy — close other apps using it and try again."
    }
}

pub fn actionable_capture_error(context: &str, err: &dyn std::fmt::Display) -> String {
    let raw = err.to_string();
    let lower = raw.to_lowercase();
    let advice = if lower.contains("permission")
        || lower.contains("denied")
        || lower.contains("not authorized")
    {
        #[cfg(target_os = "macos")]
        {
            "Grant microphone permission in System Settings → Privacy & Security → Microphone, \
             then restart the app."
        }
        #[cfg(target_os = "ios")]
        {
            "Grant microphone permission in Settings → Privacy & Security → Microphone, \
             then restart the app."
        }
        #[cfg(target_os = "linux")]
        {
            "Check that your user is in the 'audio' group \
             (e.g. `sudo usermod -aG audio $USER`, then log out and back in)."
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
        {
            "Check the OS microphone privacy settings, then restart the app."
        }
    } else if lower.contains("busy") || lower.contains("in use") || lower.contains("exclusive") {
        busy_device_advice(pipewire_active())
    } else if lower.contains("not found")
        || lower.contains("no such device")
        || lower.contains("no default input device")
        || lower.contains("no default output device")
    {
        "Run with --list-devices (or the UI device picker) to see available devices."
    } else {
        ""
    };

    if advice.is_empty() {
        format!("{context}: {raw}")
    } else {
        format!("{context}: {advice} (original error: {raw})")
    }
}

/// Standard fade applied at both ends of a prepared stimulus.
const PREPARE_FADE_MS: f32 = 20.0;
/// Standard silence padding added before and after a prepared stimulus.
const PREPARE_PADDING_MS: f32 = 250.0;

/// Prepare a signal for playback with fades and padding
#[must_use]
pub fn prepare_signal(signal: Vec<f32>, sample_rate: u32) -> Vec<f32> {
    prepare_signal_for_playback(signal, sample_rate, PREPARE_FADE_MS, PREPARE_PADDING_MS)
}

/// Prepare a signal for playback with padding but no fades.
///
/// The Dirac generator stores its only nonzero sample at index 0, exactly
/// where the Hann fade-in is 0, so the standard preparation would erase the
/// impulse entirely and play silence (Wolfram check 10).
#[must_use]
pub fn prepare_signal_without_fade(signal: Vec<f32>, sample_rate: u32) -> Vec<f32> {
    prepare_signal_for_playback(signal, sample_rate, 0.0, PREPARE_PADDING_MS)
}

/// Parse comma-separated channel list (0-based indices)
///
/// # Errors
/// Returns an error if any comma-separated entry is not a valid channel index.
pub fn parse_channel_list(s: &str) -> Result<Vec<u16>, String> {
    let mut channels = Vec::new();

    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }

        let ch: u16 = part
            .parse()
            .map_err(|_| format!("Invalid channel number: {part}"))?;

        if channels.contains(&ch) {
            return Err(format!("Duplicate channel number: {ch}"));
        }

        channels.push(ch);
    }

    if channels.is_empty() {
        return Err("Channel list is empty".to_string());
    }

    Ok(channels)
}
