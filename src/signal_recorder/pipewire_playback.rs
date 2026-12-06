//! Native PipeWire sweep playback (Linux, `pipewire-io` feature).
//!
//! The ALSA/cpal path cannot set channel positions: a stream opened
//! through the PipeWire ALSA plugin gets positions assigned by count
//! in ALSA's fixed order. For standard layouts that is handled by
//! opening at the declared width with ALSA-order indices (see
//! `SweepPlayback::set_stream_width`), but sinks with a custom
//! position order still need explicit positions. This backend talks
//! to PipeWire directly and declares the position array in the
//! stream format, so the routing contract is identical on every
//! sink: stream index `i` at the declared width carries position
//! `ALSA_POSITION_ORDER[i]`, and PipeWire links ports by position
//! name regardless of the sink's own ordering (sotf#258).
//!
//! Input capture stays on the cpal recorder: microphone sources need
//! no position semantics. The whole PipeWire main loop lives on one
//! dedicated thread per take; control flows through atomics plus a
//! `pipewire::channel` quit signal.

use super::playback::{SweepPlayback, check_output_channel, read_stimulus_mono};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;

/// SPA audio channel ids (spa/param/audio/raw.h) in ALSA's fixed
/// channel order, matching the app layer's index translation: stream
/// index `i` at any width is position `ALSA_SPA_POSITIONS[i]`.
/// Values: FL=3 FR=4 RL=12 RR=13 FC=5 LFE=6 SL=7 SR=8.
const ALSA_SPA_POSITIONS: [u32; 8] = [3, 4, 12, 13, 5, 6, 7, 8];
/// `SPA_AUDIO_CHANNEL_START_Aux` (`0x1000` in `spa/param/audio/raw.h`) for
/// stream channels beyond the 8 standard surround positions so wide streams
/// (`> 8` channels) do not collide onto `FL..SR`.
const SPA_AUDIO_CHANNEL_START_AUX: u32 = 0x1000;

struct StreamData {
    signal: Vec<f32>,
    cursor: usize,
    /// Silence frames fed after `cursor >= signal.len()` so PipeWire's graph,
    /// resampler, and sink buffers physically present the final stimulus frame
    /// before `finished` is signalled.
    drain_frames_remaining: usize,
    channels: usize,
    route: usize,
    rendered: Arc<std::sync::atomic::AtomicUsize>,
    finished: Arc<AtomicBool>,
}

enum ThreadCommand {
    Quit,
}

struct Running {
    join: Option<std::thread::JoinHandle<()>>,
    quit: pipewire::channel::Sender<ThreadCommand>,
    finished: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
}

/// Native PipeWire [`SweepPlayback`] for server/virtual sinks.
pub struct PipeWirePlayback {
    running: Option<Running>,
    stream_width: Option<u16>,
    total_frames: usize,
}

impl Default for PipeWirePlayback {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PipeWirePlayback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipeWirePlayback")
            .field("active", &self.running.is_some())
            .field("stream_width", &self.stream_width)
            .field("total_frames", &self.total_frames)
            .finish_non_exhaustive()
    }
}

impl PipeWirePlayback {
    /// Create an idle backend; playback starts with [`SweepPlayback::start`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            running: None,
            stream_width: None,
            total_frames: 0,
        }
    }

    /// Builder form of [`SweepPlayback::set_stream_width`] for the
    /// inline `&mut PipeWirePlayback::new(..)` call sites.
    #[must_use]
    pub fn with_stream_width(mut self, width: Option<u16>) -> Self {
        self.stream_width = width;
        self
    }
}

/// Resolve a target sink node id by node.name / node.description
/// match. Runs on the PipeWire thread with its own short-lived
/// registry roundtrip.
fn resolve_sink_id(
    core: &pipewire::core::Core,
    mainloop: &pipewire::main_loop::MainLoop,
    wanted: Option<&str>,
) -> Option<u32> {
    let Some(wanted) = wanted.filter(|w| !w.is_empty()) else {
        return None;
    };
    let registry = core.get_registry().ok()?;
    let found: Arc<std::sync::Mutex<Option<u32>>> = Arc::new(std::sync::Mutex::new(None));
    let found_clone = Arc::clone(&found);
    let wanted_owned = wanted.to_string();
    let _listener = registry
        .add_listener_local()
        .global(move |global| {
            if global.type_ != pipewire::types::ObjectType::Node {
                return;
            }
            let Some(props) = global.props else { return };
            let class = props.get("media.class").unwrap_or("");
            if !class.contains("Sink") {
                return;
            }
            let name = props.get("node.name").unwrap_or("");
            let description = props.get("node.description").unwrap_or("");
            if name == wanted_owned || description == wanted_owned {
                if let Ok(mut slot) = found_clone.lock() {
                    *slot = Some(global.id);
                }
            }
        })
        .register();
    // One roundtrip so existing globals are delivered before reading.
    // Iterate the loop manually instead of run()/quit(): the same
    // main loop must keep serving the stream afterwards, and a
    // quit() here would latch it shut for the real run below.
    let pending = core.sync(0).ok()?;
    let synced = Arc::new(AtomicBool::new(false));
    let synced_clone = Arc::clone(&synced);
    let _core_listener = core
        .add_listener_local()
        .done(move |id, seq| {
            if id == pipewire::core::PW_ID_CORE && seq == pending {
                synced_clone.store(true, Ordering::Release);
            }
        })
        .register();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !synced.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        mainloop
            .loop_()
            .iterate(std::time::Duration::from_millis(100));
    }
    let resolved = *found.lock().ok()?;
    resolved
}

#[allow(clippy::too_many_arguments)]
fn run_pipewire_thread(
    stimulus: Vec<f32>,
    device_name: Option<String>,
    channel: u16,
    width: u16,
    sample_rate: u32,
    rendered: Arc<std::sync::atomic::AtomicUsize>,
    finished: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    ready: SyncSender<Result<(), String>>,
    quit_rx: pipewire::channel::Receiver<ThreadCommand>,
) {
    let fail = |ready: &SyncSender<Result<(), String>>, message: String| {
        let _ = ready.send(Err(message));
    };
    pipewire::init();
    let mainloop = match pipewire::main_loop::MainLoop::new(None) {
        Ok(mainloop) => mainloop,
        Err(error) => return fail(&ready, format!("PipeWire main loop: {error}")),
    };
    let context = match pipewire::context::Context::new(&mainloop) {
        Ok(context) => context,
        Err(error) => return fail(&ready, format!("PipeWire context: {error}")),
    };
    let core = match context.connect(None) {
        Ok(core) => core,
        Err(error) => {
            return fail(
                &ready,
                format!("PipeWire connect failed (is pipewire running?): {error}"),
            );
        }
    };

    let target_id = resolve_sink_id(&core, &mainloop, device_name.as_deref());
    if device_name.is_some() && target_id.is_none() {
        log::info!(
            "[sotf-capture] PipeWire sink {:?} not found by name; using the default sink",
            device_name.as_deref().unwrap_or_default()
        );
    }

    let stream = match pipewire::stream::Stream::new(
        &core,
        "sotf-measurement",
        pipewire::properties::properties! {
            *pipewire::keys::MEDIA_TYPE => "Audio",
            *pipewire::keys::MEDIA_CATEGORY => "Playback",
            *pipewire::keys::MEDIA_ROLE => "Music",
            *pipewire::keys::NODE_DESCRIPTION => "SotF Measurement",
        },
    ) {
        Ok(stream) => stream,
        Err(error) => return fail(&ready, format!("PipeWire stream create: {error}")),
    };

    let data = StreamData {
        signal: stimulus,
        cursor: 0,
        // Feed 500 ms of post-stimulus silence through the PipeWire graph so
        // buffered quanta and downstream DSP/ALSA sink latency drain cleanly
        // before signalling completion.
        drain_frames_remaining: (sample_rate as usize / 2).max(1024),
        channels: usize::from(width),
        route: usize::from(channel),
        rendered,
        finished: Arc::clone(&finished),
    };
    let failed_clone = Arc::clone(&failed);
    let listener = stream
        .add_local_listener_with_user_data(data)
        .state_changed(move |_, _, old, new| {
            log::debug!("[sotf-capture] PipeWire stream state {old:?} -> {new:?}");
            if matches!(new, pipewire::stream::StreamState::Error(_)) {
                failed_clone.store(true, Ordering::Release);
            }
        })
        .param_changed(|_, _, id, _param| {
            log::debug!("[sotf-capture] PipeWire stream param {id} changed");
        })
        .process(|stream, data| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let chunk_data = &mut datas[0];
            let Some(slice) = chunk_data.data() else {
                return;
            };
            let stride = std::mem::size_of::<f32>() * data.channels;
            let n_frames = slice.len() / stride;
            let mut silence_frames = 0_usize;
            for frame in slice[..n_frames * stride].chunks_exact_mut(stride) {
                frame.fill(0);
                if data.cursor < data.signal.len() {
                    let sample = data.signal[data.cursor].clamp(-1.0, 1.0);
                    let start = data.route * std::mem::size_of::<f32>();
                    frame[start..start + 4].copy_from_slice(&sample.to_le_bytes());
                    data.cursor += 1;
                } else {
                    silence_frames += 1;
                }
            }
            data.rendered.store(data.cursor, Ordering::Relaxed);
            if data.cursor >= data.signal.len() {
                data.drain_frames_remaining =
                    data.drain_frames_remaining.saturating_sub(silence_frames);
                if data.drain_frames_remaining == 0 {
                    data.finished.store(true, Ordering::Release);
                }
            }
            let chunk = chunk_data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = stride as i32;
            *chunk.size_mut() = (stride * n_frames) as u32;
        })
        .register();
    let _listener = match listener {
        Ok(listener) => listener,
        Err(error) => return fail(&ready, format!("PipeWire stream listener: {error}")),
    };

    let mut position = [0_u32; 64];
    for (i, slot) in position.iter_mut().enumerate().take(usize::from(width)) {
        *slot = if i < ALSA_SPA_POSITIONS.len() {
            ALSA_SPA_POSITIONS[i]
        } else {
            SPA_AUDIO_CHANNEL_START_AUX + (i - ALSA_SPA_POSITIONS.len()) as u32
        };
    }
    let mut audio_info = libspa::param::audio::AudioInfoRaw::new();
    audio_info.set_format(libspa::param::audio::AudioFormat::F32LE);
    audio_info.set_rate(sample_rate);
    audio_info.set_channels(u32::from(width));
    audio_info.set_position(position);

    let values: Vec<u8> = match libspa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &libspa::pod::Value::Object(libspa::pod::Object {
            type_: libspa::sys::SPA_TYPE_OBJECT_Format,
            id: libspa::sys::SPA_PARAM_EnumFormat,
            properties: audio_info.into(),
        }),
    ) {
        Ok((cursor, _)) => cursor.into_inner(),
        Err(error) => return fail(&ready, format!("PipeWire format pod: {error}")),
    };
    let mut params =
        [libspa::pod::Pod::from_bytes(&values).expect("serialized pod bytes must parse back")];

    if let Err(error) = stream.connect(
        libspa::utils::Direction::Output,
        target_id,
        pipewire::stream::StreamFlags::AUTOCONNECT
            | pipewire::stream::StreamFlags::MAP_BUFFERS
            | pipewire::stream::StreamFlags::RT_PROCESS,
        &mut params,
    ) {
        return fail(&ready, format!("PipeWire stream connect: {error}"));
    }

    let mainloop_quit = mainloop.clone();
    let _quit_receiver = quit_rx.attach(mainloop.loop_(), move |_command| {
        mainloop_quit.quit();
    });

    log::info!(
        "[sotf-capture] PipeWire playback: stream {width}ch at {sample_rate}Hz, \
         routing to index {channel} (target node {target_id:?})"
    );
    let _ = ready.send(Ok(()));
    mainloop.run();
}

impl SweepPlayback for PipeWirePlayback {
    fn start(
        &mut self,
        wav: &Path,
        device: Option<&str>,
        channel: u16,
        sweep_rate: u32,
    ) -> Result<(), String> {
        if self.running.is_some() {
            return Err("playback is already active".into());
        }
        // Fallback semantics mirror CpalPlayback: without a declared
        // width, open the narrowest *standard* width that can address
        // the index (never a truncating bespoke width).
        let width = self.stream_width.unwrap_or_else(|| {
            [2_u16, 4, 6, 8]
                .into_iter()
                .find(|&w| w > channel)
                .unwrap_or(channel + 1)
        });
        check_output_channel(channel, usize::from(width))?;
        let stimulus = read_stimulus_mono(wav)?;
        self.total_frames = stimulus.len();

        let rendered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let finished = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let (quit_tx, quit_rx) = pipewire::channel::channel::<ThreadCommand>();
        let thread_rendered = Arc::clone(&rendered);
        let thread_finished = Arc::clone(&finished);
        let thread_failed = Arc::clone(&failed);
        let device_owned = device.map(str::to_string);
        let join = std::thread::Builder::new()
            .name("sotf-pipewire-playback".to_string())
            .spawn(move || {
                run_pipewire_thread(
                    stimulus,
                    device_owned,
                    channel,
                    width,
                    sweep_rate,
                    thread_rendered,
                    thread_finished,
                    thread_failed,
                    ready_tx,
                    quit_rx,
                );
            })
            .map_err(|e| format!("failed to spawn PipeWire thread: {e}"))?;

        match ready_rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(Ok(())) => {
                self.running = Some(Running {
                    join: Some(join),
                    quit: quit_tx,
                    finished,
                    failed,
                });
                let _ = rendered;
                Ok(())
            }
            Ok(Err(message)) => {
                let _ = join.join();
                Err(message)
            }
            Err(_) => {
                let _ = quit_tx.send(ThreadCommand::Quit);
                let _ = join.join();
                Err("PipeWire stream did not become ready within 10s".to_string())
            }
        }
    }

    fn set_stream_width(&mut self, width: Option<u16>) {
        self.stream_width = width;
    }

    fn is_finished(&mut self) -> bool {
        self.running
            .as_ref()
            .is_some_and(|running| running.finished.load(Ordering::Acquire))
    }

    fn check_health(&self) -> Result<(), String> {
        if self
            .running
            .as_ref()
            .is_some_and(|running| running.failed.load(Ordering::Acquire))
        {
            return Err("PipeWire output stream failed".into());
        }
        if self
            .running
            .as_ref()
            .and_then(|running| running.join.as_ref())
            .is_some_and(std::thread::JoinHandle::is_finished)
            && !self.is_finished_nonmut()
        {
            return Err("PipeWire playback thread exited before completion".into());
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<(), String> {
        if let Some(mut running) = self.running.take() {
            let _ = running.quit.send(ThreadCommand::Quit);
            if let Some(join) = running.join.take() {
                let _ = join.join();
            }
            if running.failed.load(Ordering::Acquire) {
                return Err("PipeWire output stream failed".into());
            }
        }
        Ok(())
    }
}

impl PipeWirePlayback {
    fn is_finished_nonmut(&self) -> bool {
        self.running
            .as_ref()
            .is_some_and(|running| running.finished.load(Ordering::Acquire))
    }
}

/// Whether the native PipeWire backend should serve this output
/// device selection: server/virtual endpoints (per the shared
/// classifier), or no explicit device while PipeWire is the system
/// server (the ALSA default PCM then routes through it anyway, but
/// without position control).
#[must_use]
pub fn pipewire_backend_applies(device_name: Option<&str>) -> bool {
    use crate::devices::DeviceClass;
    match device_name {
        Some(name) => matches!(
            crate::devices::classify_device(name, Some(name)),
            DeviceClass::Server | DeviceClass::Virtual
        ),
        None => crate::devices::is_pipewire(),
    }
}
