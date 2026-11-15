//! Manual probe (ignored): what widths does cpal/ALSA report for the
//! server PCMs when an 8-position PipeWire sink exists and is default?
use cpal::traits::{DeviceTrait, HostTrait};

#[test]
#[ignore = "manual probe: needs a running PipeWire session"]
fn probe_server_pcm_widths() {
    let host = cpal::default_host();
    let default_id = host.default_output_device().and_then(|d| d.id().ok());
    println!("default output id: {default_id:?}");
    for device in host.output_devices().expect("enumerate") {
        let Ok(id) = device.id() else { continue };
        let id_s = id.to_string();
        if !(id_s.contains("pipewire") || id_s.contains("default") || id_s.contains("sysdefault")) {
            continue;
        }
        let name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_default();
        let default_cfg = device.default_output_config().ok();
        let mut counts: Vec<u16> = device
            .supported_output_configs()
            .map(|cfgs| cfgs.map(|c| c.channels()).collect())
            .unwrap_or_default();
        counts.sort_unstable();
        counts.dedup();
        println!(
            "{id_s} name={name:?} default={:?} channel_counts={counts:?}",
            default_cfg.map(|c| (
                c.channels(),
                c.sample_rate(),
                format!("{:?}", c.sample_format())
            ))
        );
    }
}
