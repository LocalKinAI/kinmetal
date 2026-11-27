//! The processor's own clock, and switching the machine off.
use core::arch::asm;

/// Ticks since the machine was made, and how many there are in a second.
pub fn ticks() -> u64 {
    let t: u64;
    unsafe { asm!("mrs {t}, cntvct_el0", t = out(reg) t, options(nomem, nostack)) };
    t
}
pub fn ticks_per_second() -> u64 {
    let f: u64;
    unsafe { asm!("mrs {f}, cntfrq_el0", f = out(reg) f, options(nomem, nostack)) };
    f
}
/// Seconds since the machine was made.
pub fn seconds() -> f64 {
    ticks() as f64 / ticks_per_second() as f64
}

/// The machine off (PSCI SYSTEM_OFF, asked of whatever runs the machine).
pub fn poweroff() -> ! {
    unsafe { asm!("hvc #0", in("x0") 0x8400_0008u64, options(nomem, nostack)) };
    loop {
        unsafe { asm!("wfi", options(nomem, nostack)) };
    }
}

/// Whether the processor has the dot-product instruction (asked of the processor itself).
pub fn has_dotprod() -> bool {
    let r: u64;
    unsafe { asm!("mrs {r}, id_aa64isar0_el1", r = out(reg) r, options(nomem, nostack)) };
    (r >> 44) & 0xf != 0
}

/// The processor's own timer set to raise its interrupt after this many microseconds (which wakes a
/// stopped processor), and taken back.
pub fn wake_after(micros: u64) {
    let t = (micros as u128 * ticks_per_second() as u128 / 1_000_000).clamp(1, 0x7fff_ffff) as u64;
    unsafe { asm!("msr cntv_tval_el0, {t}", "msr cntv_ctl_el0, {on}", "isb", t = in(reg) t, on = in(reg) 1u64, options(nomem, nostack)) };
}
pub fn wake_cancel() {
    unsafe { asm!("msr cntv_ctl_el0, {off}", "isb", off = in(reg) 0u64, options(nomem, nostack)) };
}
