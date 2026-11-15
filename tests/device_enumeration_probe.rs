#[test]
#[ignore = "manual probe: prints enumerated devices"]
fn probe_devices() {
    let started = std::time::Instant::now();
    let fast = sotf_capture::devices::list_output_devices().expect("fast list");
    println!(
        "fast list_output_devices: {} devices in {:?}",
        fast.len(),
        started.elapsed()
    );
    let started = std::time::Instant::now();
    let map = sotf_capture::devices::get_audio_devices().expect("enumerate");
    println!("full get_audio_devices in {:?}", started.elapsed());
    #[cfg(target_os = "linux")]
    println!(
        "suppressed alsa errors: {}",
        sotf_capture::devices::suppressed_alsa_error_count()
    );
    for (kind, devs) in &map {
        println!("== {kind} ({}) ==", devs.len());
        for d in devs {
            println!(
                "class={:?} default={} id={:?} name={:?} default_cfg={:?} rates={:?}",
                d.device_class(),
                d.is_default,
                d.device_id,
                d.name,
                d.default_config
                    .as_ref()
                    .map(|c| (c.channels, c.sample_rate)),
                d.available_sample_rates
            );
        }
    }
}
