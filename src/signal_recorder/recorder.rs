//! Mono capture backends for measurement takes.
//!
//! Capture records one hardware input channel per microphone while a
//! separate [`SweepPlayback`](super::playback::SweepPlayback) backend plays
//! the stimulus. Backends own only the input side: device lookup,
//! channel and rate negotiation, stream lifetime, and ring draining.
//!
//! [`CpalRecorder`] is the production backend used by the sweep capture
//! entry points. Emulated backends live behind the `test-util` feature
//! (see `super::fake`) so hardware-free tests run the same orchestration
//! (pre-roll, polling, tail capture, gating) as production.

// Rust guideline compliant 2026-02-21

#[cfg(feature = "capture-io")]
use std::sync::Arc;
#[cfg(feature = "capture-io")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Input configuration negotiated with the device at capture start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NegotiatedInput {
    /// Hardware input channel count of the opened stream.
    pub hardware_channels: usize,
    /// Input rate actually negotiated; may differ from requested.
    pub sample_rate: u32,
}

/// One drained capture: mono samples per requested channel.
#[derive(Debug)]
pub struct RecordedTake {
    /// Raw mono captures in requested-channel order (not drift-corrected).
    pub recorded_per_channel: Vec<Vec<f32>>,
    /// Input sample rate the samples were captured at.
    pub analysis_sample_rate: u32,
    /// Input samples dropped because capture rings filled (R6).
    pub dropped_samples: u64,
}

/// Mono capture on selected hardware input channels.
///
/// Implementations open the named input device (or the default one),
/// negotiate a stream covering `channels` at `sample_rate` when the
/// hardware supports it, and capture until [`SweepRecorder::stop`].
/// Each successful `start` must be followed by exactly one `stop`; a
/// failed `start` needs no matching `stop`.
pub trait SweepRecorder {
    /// Return retained input-clock diagnostics after the stream has stopped.
    ///
    /// Native backends preserve them until the next start attempt. Snapshots
    /// must identify actual devices and physical channels; unknown positions
    /// must remain explicit. Backends without this evidence return an empty list.
    fn transport_evidence(&self) -> Vec<super::CaptureInputEvidence> {
        Vec::new()
    }

    /// Attach a live level meter fed from the capture path.
    ///
    /// The default ignores the meter (emulated backends may still fold
    /// their generated take into it at `stop`). Production backends
    /// update it from the audio callback with lock-free stores only.
    fn set_level_meter(&mut self, _meter: std::sync::Arc<super::level_meter::CaptureLevelMeter>) {}

    /// Open the device and start capturing `channels`.
    ///
    /// # Errors
    ///
    /// Returns a message when no channels are requested, the device is
    /// unavailable, a channel is out of range, or the stream fails.
    fn start(
        &mut self,
        device: Option<&str>,
        channels: &[u16],
        sample_rate: u32,
        expected_duration_secs: f64,
    ) -> Result<NegotiatedInput, String>;

    /// Samples captured on the first requested channel (progress only).
    fn captured_samples(&self) -> usize;

    /// Read received frame counts for every independently clocked input stream.
    ///
    /// Reuse `counts` storage. One-clock backends use the default; independent
    /// streams must report each clock separately for readiness and tail checks.
    fn input_frame_counts(&self, counts: &mut Vec<usize>) {
        counts.clear();
        counts.push(self.captured_samples());
    }

    /// Whether requested channels share one hardware sample timeline.
    fn shares_input_timeline(&self) -> bool {
        true
    }

    /// Report asynchronous stream errors or transport loss before accepting a take.
    ///
    /// Backends with asynchronous errors must override this method and latch
    /// errors until the next successful start.
    ///
    /// # Errors
    /// Returns a message when the active acquisition is no longer valid.
    fn check_health(&self) -> Result<(), String> {
        Ok(())
    }

    /// Halt capture and return the drained take.
    ///
    /// # Errors
    ///
    /// Returns a message when capture never started or cannot stop cleanly.
    fn stop(&mut self) -> Result<RecordedTake, String>;
}

/// Validate requested input channels against hardware capacity.
///
/// # Errors
///
/// Returns a message naming the first offending channel and capacity.
pub fn check_input_channels(channels: &[u16], hardware_channels: usize) -> Result<(), String> {
    if let Some(&channel) = channels
        .iter()
        .find(|channel| (**channel as usize) >= hardware_channels)
    {
        return Err(format!(
            "Input channel {channel} exceeds hardware channel count {hardware_channels} (channels are 0-indexed)"
        ));
    }
    Ok(())
}

#[cfg(feature = "capture-io")]
#[derive(Debug)]
pub(super) struct InputRings<'a> {
    pub producers: &'a mut [rtrb::Producer<f32>],
    pub counts: &'a [Arc<AtomicUsize>],
    pub channels: &'a [usize],
    pub overruns: &'a AtomicUsize,
    pub failed: &'a AtomicBool,
    pub meter: Option<&'a super::level_meter::CaptureLevelMeter>,
    pub continuity: &'a [Arc<super::continuity::Continuity>],
}

#[cfg(feature = "capture-io")]
pub(super) fn capture_channels<T>(data: &[T], hardware_channels: usize, rings: &mut InputRings<'_>)
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    if hardware_channels == 0
        || !data.len().is_multiple_of(hardware_channels)
        || data.chunks_exact(hardware_channels).any(|frame| {
            rings.channels.iter().any(|channel| {
                !<f32 as cpal::FromSample<T>>::from_sample_(frame[*channel]).is_finite()
            })
        })
    {
        rings.failed.store(true, Ordering::Release);
        for clock in rings.continuity {
            clock.begin(data.len().checked_div(hardware_channels).unwrap_or(0));
            clock.invalidate();
        }
        return;
    }
    let frames = data.len() / hardware_channels;
    if let Some(meter) = rings.meter {
        for &channel in rings.channels {
            meter.record_converted(data, hardware_channels, channel);
        }
    }
    for (index, &channel) in rings.channels.iter().enumerate() {
        let start = rings.continuity[index].begin(frames);
        let written = super::write::write_selected_channel_to_ring(
            &mut rings.producers[index],
            data,
            hardware_channels,
            channel,
        );
        rings.counts[index].fetch_add(written, Ordering::Relaxed);
        if written < frames {
            rings.continuity[index].miss(start + written, frames - written);
            rings
                .overruns
                .fetch_add(frames - written, Ordering::Relaxed);
        }
    }
}

#[cfg(all(test, feature = "capture-io"))]
mod callback_tests {
    use super::*;

    #[test]
    fn native_recorder_retains_channel_provenance_and_clears_it_on_next_attempt() {
        let mut recorder = CpalRecorder::new("loss test");
        recorder.input_device_id = "synthetic-native-id".into();
        recorder.input_selector = "synthetic device".into();
        recorder.input_channels = vec![3, 1];
        recorder.sample_rate = 48000;
        recorder.continuity = (0..2)
            .map(|_| Arc::new(super::super::continuity::Continuity::default()))
            .collect();
        let (first, mut first_read) = rtrb::RingBuffer::new(1);
        let (second, mut second_read) = rtrb::RingBuffer::new(1);
        let mut producers = [first, second];
        let counts = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
        capture_channels(
            &[0.25_f32; 12],
            4,
            &mut InputRings {
                producers: &mut producers,
                counts: &counts,
                channels: &[3, 1],
                overruns: &recorder.overruns,
                failed: &recorder.failed,
                meter: None,
                continuity: &recorder.continuity,
            },
        );
        assert_eq!(first_read.pop().unwrap(), 0.25);
        assert_eq!(second_read.pop().unwrap(), 0.25);
        assert!(
            recorder
                .check_health()
                .unwrap_err()
                .contains("lost 4 input samples")
        );
        let evidence = recorder.transport_evidence();
        assert_eq!(evidence.len(), 2);
        for (index, report) in evidence.iter().enumerate() {
            assert_eq!(report.device_id, "synthetic-native-id");
            assert_eq!(report.sample_rate_hz, 48000);
            assert_eq!(report.clock_index, 0);
            assert_eq!(report.routes[0].hardware_channel, [3, 1][index]);
            assert_eq!(
                report.continuity.intervals,
                [super::super::CaptureMissingInterval {
                    start_frame: 1,
                    end_frame: 3
                }]
            );
        }
        assert!(recorder.start(None, &[], 48000, 0.1).is_err());
        assert_eq!(recorder.transport_evidence().len(), 0);
    }

    #[test]
    fn selected_channels_meter_and_sample_loss_survive_callback_extraction() {
        let (first, mut first_read) = rtrb::RingBuffer::new(1);
        let (second, mut second_read) = rtrb::RingBuffer::new(1);
        let mut producers = [first, second];
        let counts = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
        let overruns = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let meter = super::super::level_meter::CaptureLevelMeter::new();
        let continuity: Vec<_> = (0..2)
            .map(|_| Arc::new(super::super::continuity::Continuity::default()))
            .collect();
        capture_channels(
            &[0.1_f32, 0.2, 0.3, -0.4, -0.5, -0.6],
            3,
            &mut InputRings {
                producers: &mut producers,
                counts: &counts,
                channels: &[2, 0],
                overruns: &overruns,
                failed: &failed,
                meter: Some(&meter),
                continuity: &continuity,
            },
        );
        assert_eq!(first_read.pop().unwrap(), 0.3);
        assert_eq!(second_read.pop().unwrap(), 0.1);
        assert!(
            counts
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1)
        );
        assert_eq!(overruns.load(Ordering::Relaxed), 2);
        assert!(!failed.load(Ordering::Relaxed));
        assert!((meter.snapshot().peak_hold_dbfs.unwrap() - 20.0 * 0.6_f32.log10()).abs() < 1e-4);
    }

    #[test]
    fn invalid_blocks_fail_before_changing_any_input_ring_or_progress() {
        for (data, channels) in [(&[f32::NAN, 0.0][..], 2), (&[0.1][..], 2), (&[][..], 0)] {
            let (producer, mut consumer) = rtrb::RingBuffer::new(8);
            let mut producers = [producer];
            let counts = [Arc::new(AtomicUsize::new(0))];
            let failed = AtomicBool::new(false);
            let overruns = AtomicUsize::new(0);
            let continuity = [Arc::new(super::super::continuity::Continuity::default())];
            capture_channels(
                data,
                channels,
                &mut InputRings {
                    producers: &mut producers,
                    counts: &counts,
                    channels: &[0],
                    overruns: &overruns,
                    failed: &failed,
                    meter: None,
                    continuity: &continuity,
                },
            );
            assert!(failed.load(Ordering::Relaxed));
            assert!(consumer.pop().is_err());
            assert_eq!(counts[0].load(Ordering::Relaxed), 0);
            assert_eq!(overruns.load(Ordering::Relaxed), 0);
            assert!(continuity[0].snapshot().invalid_block_or_stream_error);
        }
    }
}

/// cpal-native [`SweepRecorder`] without emulation.
///
/// Opens a cpal input stream at the requested rate when the device
/// supports it; otherwise falls back to the device default rate and
/// reports it so the caller resamples the reference.
#[cfg(feature = "capture-io")]
struct DrainState {
    consumers: Vec<rtrb::Consumer<f32>>,
    buffers: Vec<Vec<f32>>,
}

#[cfg(feature = "capture-io")]
impl DrainState {
    fn drain_available(&mut self) -> Result<(), String> {
        for (consumer, buffer) in self.consumers.iter_mut().zip(self.buffers.iter_mut()) {
            let slots = consumer.slots();
            if slots == 0 {
                continue;
            }
            if buffer.len().saturating_add(slots) > crate::limits::MAX_CAPTURE_FRAMES {
                return Err("capture exceeded bounded input storage".into());
            }
            if let Ok(chunk) = consumer.read_chunk(slots) {
                let (first, second) = chunk.as_slices();
                buffer.extend_from_slice(first);
                buffer.extend_from_slice(second);
                chunk.commit_all();
            }
        }
        Ok(())
    }
}

#[cfg(feature = "capture-io")]
pub struct CpalRecorder {
    log_tag: String,
    stream: Option<cpal::Stream>,
    drain: std::sync::Mutex<DrainState>,
    counts: Vec<Arc<AtomicUsize>>,
    overruns: Arc<AtomicUsize>,
    failed: Arc<AtomicBool>,
    sample_rate: u32,
    level_meter: Option<Arc<super::level_meter::CaptureLevelMeter>>,
    continuity: Vec<Arc<super::continuity::Continuity>>,
    input_channels: Vec<u16>,
    input_device_id: String,
    input_selector: String,
}

#[cfg(feature = "capture-io")]
impl std::fmt::Debug for CpalRecorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpalRecorder")
            .field("active", &self.stream.is_some())
            .field("channels", &self.input_channels.len())
            .field("sample_rate", &self.sample_rate)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "capture-io")]
impl CpalRecorder {
    /// Create an idle recorder; capture starts with [`SweepRecorder::start`].
    pub fn new(log_tag: impl Into<String>) -> Self {
        Self {
            log_tag: log_tag.into(),
            stream: None,
            drain: std::sync::Mutex::new(DrainState {
                consumers: Vec::new(),
                buffers: Vec::new(),
            }),
            counts: Vec::new(),
            overruns: Arc::new(AtomicUsize::new(0)),
            failed: Arc::new(AtomicBool::new(false)),
            sample_rate: 0,
            level_meter: None,
            continuity: Vec::new(),
            input_channels: Vec::new(),
            input_device_id: String::new(),
            input_selector: String::new(),
        }
    }
}

#[cfg(feature = "capture-io")]
impl SweepRecorder for CpalRecorder {
    fn transport_evidence(&self) -> Vec<super::CaptureInputEvidence> {
        if self.stream.is_some() {
            return Vec::new();
        }
        self.continuity
            .iter()
            .zip(&self.input_channels)
            .enumerate()
            .map(
                |(index, (clock, &hardware_channel))| super::CaptureInputEvidence {
                    clock_index: 0,
                    device_selector: self.input_selector.clone(),
                    device_id: self.input_device_id.clone(),
                    sample_rate_hz: self.sample_rate,
                    routes: vec![super::CaptureInputRoute {
                        input_index: index,
                        hardware_channel,
                    }],
                    continuity: clock.snapshot(),
                },
            )
            .collect()
    }

    fn set_level_meter(&mut self, meter: Arc<super::level_meter::CaptureLevelMeter>) {
        self.level_meter = Some(meter);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep the ordered acquisition and artifact-processing phases together so cleanup and provenance remain explicit."
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "The fixed maximum frame count is exactly representable in f64."
    )]
    fn start(
        &mut self,
        device: Option<&str>,
        channels: &[u16],
        sample_rate: u32,
        expected_duration_secs: f64,
    ) -> Result<NegotiatedInput, String> {
        use super::misc::{actionable_capture_error, capture_capacity};
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        let tag = self.log_tag.as_str();
        if self.stream.is_some() {
            return Err("capture is already active".into());
        }
        self.continuity.clear();
        self.input_channels.clear();
        self.input_device_id.clear();
        if channels.is_empty() {
            return Err(format!("[{tag}] No input channels requested"));
        }

        let host = crate::devices::get_host_for_device(device);
        let input_device = if let Some(dev_name) = device {
            log::info!("[{tag}] Looking for input device: {dev_name}");
            crate::devices::find_device(&host, dev_name, true).map_err(|e| {
                actionable_capture_error(&format!("[{tag}] Input device not usable"), &e)
            })?
        } else {
            log::debug!("[{tag}] Using default input device");
            host.default_input_device().ok_or_else(|| {
                actionable_capture_error(&format!("[{tag}]"), &"No default input device available")
            })?
        };

        log::info!(
            "[{tag}] Input device: {}",
            input_device
                .description()
                .map_or_else(|_| "Unknown Device".to_string(), |d| d.name().to_string())
        );

        let default_input_config = input_device.default_input_config().map_err(|e| {
            actionable_capture_error(&format!("[{tag}] Failed to get default input config"), &e)
        })?;

        let supported: Vec<_> = input_device
            .supported_input_configs()
            .map_err(|error| error.to_string())?
            .collect();
        let min_channels = channels
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or("input channel overflow")?;
        let selected =
            super::choose::choose_measurement_input_config(&supported, min_channels, sample_rate)
                .unwrap_or(super::types::MeasurementInputConfig {
                    channels: default_input_config.channels(),
                    sample_rate: default_input_config.sample_rate(),
                    sample_format: default_input_config.sample_format(),
                });
        let hardware_input_channels = selected.channels as usize;
        let input_sample_rate = selected.sample_rate;
        if input_sample_rate != sample_rate {
            log::warn!(
                "[{tag}] INPUT SAMPLE RATE MISMATCH: recording at {input_sample_rate}Hz but sweep/reference at {sample_rate}Hz",
            );
        }

        check_input_channels(channels, hardware_input_channels)?;

        let input_config = cpal::StreamConfig {
            channels: u16::try_from(hardware_input_channels)
                .map_err(|_| "hardware input channel count exceeds u16".to_string())?,
            sample_rate: input_sample_rate,
            buffer_size: cpal::BufferSize::Default,
        };

        log::info!(
            "[{tag}] Recording from input channels {channels:?} (0-indexed) out of {hardware_input_channels} total channels at {input_sample_rate}Hz",
        );

        // One lock-free burst ring per channel (drained incrementally during
        // check_health() into pre-allocated Vecs so slow playback startup or
        // PipeWire connection delays cannot overrun the ring).
        let frames = (expected_duration_secs + 4.5) * f64::from(input_sample_rate);
        if !frames.is_finite() || frames <= 0.0 || frames > crate::limits::MAX_CAPTURE_FRAMES as f64
        {
            return Err("capture duration exceeds bounded input storage".into());
        }
        let expected_capacity = capture_capacity(input_sample_rate, expected_duration_secs, 4.5);
        let ring_capacity = (input_sample_rate as usize * 4)
            .max(16_384)
            .min(expected_capacity.max(16_384));
        crate::limits::capture_bytes(
            channels.len(),
            expected_capacity.saturating_add(ring_capacity),
            input_sample_rate,
            0,
        )?;
        let mut producers = Vec::with_capacity(channels.len());
        let mut consumers = Vec::with_capacity(channels.len());
        let mut buffers = Vec::with_capacity(channels.len());
        let mut counts = Vec::with_capacity(channels.len());
        for _ in channels {
            let (producer, consumer) = rtrb::RingBuffer::<f32>::new(ring_capacity);
            producers.push(producer);
            consumers.push(consumer);
            let mut buf = Vec::new();
            buf.try_reserve(expected_capacity)
                .map_err(|e| format!("cannot allocate capture buffer: {e}"))?;
            buffers.push(buf);
            counts.push(Arc::new(AtomicUsize::new(0)));
        }
        let counts_callback: Vec<Arc<AtomicUsize>> = counts.iter().map(Arc::clone).collect();
        let continuity: Vec<_> = channels
            .iter()
            .map(|_| Arc::new(super::continuity::Continuity::default()))
            .collect();
        let callback_continuity = continuity.clone();
        let error_continuity = continuity.clone();
        self.input_device_id = input_device
            .id()
            .map_err(|e| format!("cannot identify input device: {e}"))?
            .to_string();
        device
            .unwrap_or("default input")
            .clone_into(&mut self.input_selector);
        self.input_channels = channels.to_vec();
        self.continuity = continuity;
        self.sample_rate = input_sample_rate;
        let overruns = Arc::new(AtomicUsize::new(0));
        let overruns_callback = Arc::clone(&overruns);
        let channels_vec: Vec<usize> = channels.iter().map(|&c| c as usize).collect();
        let failed = Arc::new(AtomicBool::new(false));
        let callback_failed = Arc::clone(&failed);
        let error_failed = Arc::clone(&failed);
        let level_meter = self.level_meter.clone();

        macro_rules! build_typed {
            ($sample_ty:ty) => {
                input_device.build_input_stream(
                    input_config,
                    move |data: &[$sample_ty], _: &cpal::InputCallbackInfo| {
                        capture_channels(
                            data,
                            hardware_input_channels,
                            &mut InputRings {
                                producers: &mut producers,
                                counts: &counts_callback,
                                channels: &channels_vec,
                                overruns: &overruns_callback,
                                failed: &callback_failed,
                                meter: level_meter.as_deref(),
                                continuity: &callback_continuity,
                            },
                        );
                    },
                    move |_| {
                        error_failed.store(true, Ordering::Release);
                        for clock in &error_continuity {
                            clock.invalidate();
                        }
                    },
                    None,
                )
            };
        }
        let stream = match selected.sample_format {
            cpal::SampleFormat::F32 => build_typed!(f32),
            cpal::SampleFormat::F64 => build_typed!(f64),
            cpal::SampleFormat::I8 => build_typed!(i8),
            cpal::SampleFormat::I16 => build_typed!(i16),
            cpal::SampleFormat::I24 => build_typed!(cpal::I24),
            cpal::SampleFormat::I32 => build_typed!(i32),
            cpal::SampleFormat::I64 => build_typed!(i64),
            cpal::SampleFormat::U8 => build_typed!(u8),
            cpal::SampleFormat::U16 => build_typed!(u16),
            cpal::SampleFormat::U24 => build_typed!(cpal::U24),
            cpal::SampleFormat::U32 => build_typed!(u32),
            cpal::SampleFormat::U64 => build_typed!(u64),
            other => return Err(format!("unsupported input sample format: {other:?}")),
        }
        .map_err(|e| {
            actionable_capture_error(&format!("[{tag}] Failed to build input stream"), &e)
        })?;

        stream.play().map_err(|e| {
            actionable_capture_error(&format!("[{tag}] Failed to start input stream"), &e)
        })?;
        log::debug!("[{tag}] Recording started");

        self.stream = Some(stream);
        if let Ok(mut guard) = self.drain.lock() {
            guard.consumers = consumers;
            guard.buffers = buffers;
        }
        self.counts = counts;
        self.overruns = overruns;
        self.failed = failed;
        self.sample_rate = input_sample_rate;

        Ok(NegotiatedInput {
            hardware_channels: hardware_input_channels,
            sample_rate: input_sample_rate,
        })
    }

    fn captured_samples(&self) -> usize {
        self.counts
            .first()
            .map_or(0, |count| count.load(Ordering::Relaxed))
    }

    fn check_health(&self) -> Result<(), String> {
        if let Ok(mut guard) = self.drain.lock() {
            guard.drain_available()?;
        }
        if self.failed.load(Ordering::Acquire) {
            return Err("input audio stream failed".into());
        }
        let lost = self.overruns.load(Ordering::Relaxed);
        if lost != 0 {
            return Err(format!("capture lost {lost} input samples"));
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<RecordedTake, String> {
        if self.stream.take().is_none() {
            return Err(format!(
                "[{}] Recorder stopped without a matching start",
                self.log_tag
            ));
        }
        let recorded_per_channel = {
            let mut guard = self
                .drain
                .lock()
                .map_err(|_| "capture drain lock poisoned".to_string())?;
            guard.drain_available()?;
            guard.consumers.clear();
            std::mem::take(&mut guard.buffers)
        };
        let _ = std::mem::take(&mut self.counts);
        let dropped_samples = self.overruns.load(Ordering::Relaxed);
        if dropped_samples > 0 {
            log::warn!(
                "[{}] Dropped {dropped_samples} input samples because the capture ring buffer filled",
                self.log_tag
            );
        }
        self.check_health()?;
        Ok(RecordedTake {
            recorded_per_channel,
            analysis_sample_rate: self.sample_rate,
            dropped_samples: dropped_samples as u64,
        })
    }
}
