//! Process memory, as the OS reports it.
fn ru() -> libc::rusage {
    unsafe {
        let mut r = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        r
    }
}
/// Peak resident set size in bytes (macOS reports bytes, Linux kilobytes).
pub fn peak_rss() -> u64 {
    let v = ru().ru_maxrss as u64;
    if cfg!(target_os = "macos") {
        v
    } else {
        v * 1024
    }
}
pub fn peak_rss_mb() -> f64 {
    peak_rss() as f64 / 1e6
}
/// User + system CPU seconds consumed so far.
pub fn cpu_seconds() -> f64 {
    let r = ru();
    let f = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    f(r.ru_utime) + f(r.ru_stime)
}
