//! Silence alsa-lib's default stderr error reporting (Linux).
//!
//! Enumerating devices makes ALSA probe every PCM on the system
//! (`dmix`, `dsnoop`, `route`, ...), and alsa-lib prints every failed
//! probe to stderr (`unable to open slave`, `Found no matching
//! channel map`, ...). Users see a wall of errors on first launch and
//! reasonably conclude the app is broken (sotf#246 report). cpal
//! already surfaces real failures as Rust errors, so the library-level
//! stderr handler adds only noise.
//!
//! [`install_alsa_error_handler`] replaces it with a counting no-op.
//! Set `SOTF_ALSA_VERBOSE=1` to keep alsa-lib's default stderr output
//! for debugging.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

static INSTALL: Once = Once::new();
static SUPPRESSED: AtomicU64 = AtomicU64::new(0);

/// Number of alsa-lib error reports swallowed since install.
/// Exposed for diagnostics output.
#[must_use]
pub fn suppressed_alsa_error_count() -> u64 {
    SUPPRESSED.load(Ordering::Relaxed)
}

// The C handler type is variadic (`...(fmt, ...)`). This handler reads
// none of its arguments — it only counts the call — so the variadic
// tail can be ignored entirely: on the System V AMD64 and AArch64
// ABIs (the Linux targets we ship) a callee that never touches the
// variadic arguments is indistinguishable from a variadic callee.
// Defining it with the fixed parameters only, then casting the
// function pointer below, relies on exactly that.
extern "C" fn counting_handler(
    _file: *const std::ffi::c_char,
    _line: std::ffi::c_int,
    _function: *const std::ffi::c_char,
    _err: std::ffi::c_int,
    _fmt: *const std::ffi::c_char,
) {
    SUPPRESSED.fetch_add(1, Ordering::Relaxed);
}

/// Replace alsa-lib's stderr error handler with a counting no-op.
///
/// Idempotent, safe to call from any thread, and a no-op when
/// `SOTF_ALSA_VERBOSE=1` is set. Call before first device enumeration.
pub fn install_alsa_error_handler() {
    if std::env::var_os("SOTF_ALSA_VERBOSE").is_some_and(|v| v == "1") {
        return;
    }
    INSTALL.call_once(|| {
        // SAFETY: `snd_lib_error_set_handler` installs a process-wide
        // function pointer; passing a valid 'static fn pointer is the
        // whole contract. The cast is sound per the comment on
        // `counting_handler`: the handler reads no argument, so the
        // variadic tail is never touched.
        // The handler type is Option<variadic fn>; our handler's bit
        // pattern (a non-null fn address) is the Some representation.
        let handler: alsa_sys::snd_lib_error_handler_t = unsafe {
            std::mem::transmute::<*const (), alsa_sys::snd_lib_error_handler_t>(
                counting_handler as *const (),
            )
        };
        // SAFETY: see above; alsa-sys links the same libasound cpal
        // already loads, so the symbol is present whenever this code
        // compiles (linux + capture-io).
        unsafe {
            alsa_sys::snd_lib_error_set_handler(handler);
        }
        log::debug!("[AUDIO] alsa-lib stderr handler silenced (SOTF_ALSA_VERBOSE=1 restores)");
    });
}
