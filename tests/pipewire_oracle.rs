//! Manual `PipeWire` channel-mapping oracle (ignored by default).
//!
//! Plays a 1 kHz tone on one index of an N-channel cpal/ALSA output
//! stream so an external driver can record a `PipeWire` sink's monitor
//! and see which sink position actually received the energy. This is
//! the measurement behind the #258 width/position rules: it proves
//! where each (stream width, index) pair lands through the
//! ALSA->PipeWire path instead of assuming a channel map.
//!
//! Environment:
//!   `SOTF_ORACLE_DEVICE`   cpal output device name/id substring
//!                        (default: "default")
//!   `SOTF_ORACLE_WIDTH`    stream channel count (default: 8)
//!   `SOTF_ORACLE_INDEX`    channel index to energize (default: 0)
//!   `SOTF_ORACLE_SECS`     tone duration seconds (default: 2)

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

#[test]
#[ignore = "manual oracle: needs a running PipeWire session + test sink"]
fn play_tone_at_width_and_index() {
    let device_substr =
        std::env::var("SOTF_ORACLE_DEVICE").unwrap_or_else(|_| "default".to_string());
    let width: u16 = std::env::var("SOTF_ORACLE_WIDTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let index: u16 = std::env::var("SOTF_ORACLE_INDEX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let secs: u64 = std::env::var("SOTF_ORACLE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);

    let host = cpal::default_host();
    let device = host
        .output_devices()
        .expect("enumerate outputs")
        .find(|d| {
            d.id()
                .is_ok_and(|id| id.to_string() == format!("alsa:{device_substr}"))
        })
        .or_else(|| host.default_output_device())
        .expect("output device");

    let config = cpal::StreamConfig {
        channels: width,
        sample_rate: 48_000,
        buffer_size: cpal::BufferSize::Fixed(480),
    };
    let mut phase = 0.0f32;
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                data.fill(0.0);
                let width = usize::from(width);
                for frame in data.chunks_exact_mut(width) {
                    phase += 2.0 * std::f32::consts::PI * 1000.0 / 48_000.0;
                    frame[usize::from(index)] = 0.5 * phase.sin();
                }
            },
            |err| eprintln!("stream error: {err}"),
            None,
        )
        .expect("build output stream");
    stream.play().expect("play");
    println!(
        "playing width={width} index={index} on device id={:?}",
        device.id()
    );
    std::thread::sleep(std::time::Duration::from_secs(secs));
    drop(stream);
}

/// Same oracle, but through the production `CpalPlayback` backend
/// (chooser + stream-width plumbing), playing a generated stimulus
/// WAV. Env: `SOTF_ORACLE_WIDTH` / `SOTF_ORACLE_INDEX` as above.
#[test]
#[ignore = "manual oracle: needs a running PipeWire session + test sink"]
#[expect(
    clippy::cast_precision_loss,
    reason = "Manual oracle tone generator uses short sample counts."
)]
fn play_via_cpal_playback() {
    use sotf_capture::signal_recorder::{CpalPlayback, SweepPlayback};

    let width: u16 = std::env::var("SOTF_ORACLE_WIDTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let index: u16 = std::env::var("SOTF_ORACLE_INDEX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let secs: usize = std::env::var("SOTF_ORACLE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);

    let dir = std::env::temp_dir().join("sotf-oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let wav_path = dir.join("tone.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for i in 0..48_000 * secs {
            let sample = 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin();
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    let mut playback = CpalPlayback::new();
    playback.set_stream_width(Some(width));
    let device = std::env::var("SOTF_ORACLE_DEVICE").unwrap_or_else(|_| "alsa:default".to_string());
    playback
        .start(&wav_path, Some(&device), index, 48_000)
        .expect("start playback");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while !playback.is_finished() {
        playback.check_health().expect("playback health");
        assert!(
            std::time::Instant::now() < deadline,
            "playback did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    playback.stop().expect("stop");
    println!("cpal playback width={width} index={index} done");
}

/// Same oracle through the native `PipeWire` backend. Env:
/// `SOTF_ORACLE_DEVICE` (sink node.name/description or `default`),
/// `SOTF_ORACLE_WIDTH`, `SOTF_ORACLE_INDEX`.
#[cfg(all(target_os = "linux", target_env = "gnu", feature = "pipewire-io"))]
#[test]
#[ignore = "manual oracle: needs a running PipeWire session + test sink"]
#[expect(
    clippy::cast_precision_loss,
    reason = "Manual oracle tone generator uses short sample counts."
)]
fn play_via_pipewire_playback() {
    use sotf_capture::signal_recorder::{PipeWirePlayback, SweepPlayback};
    let _ = env_logger::try_init();

    let width: u16 = std::env::var("SOTF_ORACLE_WIDTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let index: u16 = std::env::var("SOTF_ORACLE_INDEX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let secs: usize = std::env::var("SOTF_ORACLE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let device = std::env::var("SOTF_ORACLE_DEVICE").unwrap_or_else(|_| "sotf-test-sink".into());

    let dir = std::env::temp_dir().join("sotf-oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let wav_path = dir.join("tone.wav");
    if !wav_path.exists() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for i in 0..48_000 * secs {
            let sample = 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin();
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    let mut playback = PipeWirePlayback::new().with_stream_width(Some(width));
    playback
        .start(&wav_path, Some(&device), index, 48_000)
        .expect("start pipewire playback");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while !playback.is_finished() {
        playback.check_health().expect("pipewire playback health");
        assert!(
            std::time::Instant::now() < deadline,
            "pipewire playback did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    playback.stop().expect("stop");
    println!("pipewire playback width={width} index={index} done");
}
