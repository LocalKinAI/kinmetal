//! Interrupts, used for one thing only: a processor with nothing to do stops (`wfi`) until something
//! happens — a key on the serial line for the first, a call from the first for the others. Nothing is
//! ever "taken" as an interrupt: they stay masked, wake the processor all the same, and are asked for and
//! cleared by hand. QEMU "virt" with a version 3 controller: the distributor at 0x0800_0000, a
//! redistributor for every processor from 0x080A_0000, the processor's own side in its registers.
use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

const GICD: usize = 0x0800_0000;
const GICR: usize = 0x080A_0000;
const FRAME: usize = 0x2_0000;
/// The serial line's interrupt (shared interrupt 1).
pub const SERIAL: usize = 33;

static THERE: AtomicBool = AtomicBool::new(false);

use crate::mmio::{r32 as r, w32 as w};

/// Once, by the first processor. Without a version 3 controller nothing is set up and `wait` does not stop.
pub fn init() {
    if (r(GICD + 0xFFE8) >> 4) & 0xf != 3 {
        return;
    }
    // interrupts of group 1, routed by affinity
    w(GICD, (1 << 4) | (1 << 1));
    THERE.store(true, Relaxed);
    enable_shared(SERIAL);
    init_processor();
}

/// A device's interrupt: group 1, to the first processor, on.
pub fn enable_shared(n: usize) {
    if !THERE.load(Relaxed) {
        return;
    }
    w(GICD + 0x80 + 4 * (n / 32), r(GICD + 0x80 + 4 * (n / 32)) | 1 << (n % 32));
    crate::mmio::w64(GICD + 0x6000 + 8 * n, 0);
    w(GICD + 0x100 + 4 * (n / 32), 1 << (n % 32));
}

/// By every processor: its redistributor woken, the call from another processor (software interrupt 0)
/// put in group 1 and on, all priorities let through, signalling on.
pub fn init_processor() {
    if !THERE.load(Relaxed) {
        return;
    }
    let me: u64;
    unsafe { asm!("mrs {m}, mpidr_el1", m = out(reg) me, options(nomem, nostack)) };
    let me = ((me >> 8) & 0xff00_0000) | (me & 0x00ff_ffff);
    let mut rd = GICR;
    loop {
        let kind = crate::mmio::r64(rd + 8);
        if kind >> 32 == me {
            break;
        }
        if kind & (1 << 4) != 0 {
            return; // the last one, and none was ours
        }
        rd += FRAME;
    }
    w(rd + 0x14, r(rd + 0x14) & !2);
    while r(rd + 0x14) & 4 != 0 {}
    let sgi = rd + 0x1_0000;
    // the call from another processor (0) and the processor's own timer (27)
    w(sgi + 0x80, r(sgi + 0x80) | 1 | 1 << 27);
    w(sgi + 0x100, 1 | 1 << 27);
    unsafe {
        asm!(
            "mrs {t}, S3_0_C12_C12_5",      // ICC_SRE_EL1: the registers, not memory
            "orr {t}, {t}, #1",
            "msr S3_0_C12_C12_5, {t}",
            "isb",
            "mov {t}, #0xff",
            "msr S3_0_C4_C6_0, {t}",        // ICC_PMR_EL1
            "mov {t}, #1",
            "msr S3_0_C12_C12_7, {t}",      // ICC_IGRPEN1_EL1
            "isb",
            t = out(reg) _,
            options(nomem, nostack)
        )
    };
}

/// Call every other processor (software interrupt 0).
pub fn call_others() {
    if THERE.load(Relaxed) {
        unsafe { asm!("msr S3_0_C12_C11_5, {v}", "isb", v = in(reg) 1u64 << 40, options(nomem, nostack)) };
    }
}

/// Stop until something happens, and clear what happened.
pub fn wait() {
    if !THERE.load(Relaxed) {
        return core::hint::spin_loop();
    }
    let got: u64;
    unsafe {
        asm!("wfi", "mrs {g}, S3_0_C12_C12_0", g = out(reg) got, options(nomem, nostack)); // ICC_IAR1_EL1
        if got & 0xff_ffff < 1020 {
            asm!("msr S3_0_C12_C12_1, {g}", g = in(reg) got, options(nomem, nostack)); // ICC_EOIR1_EL1
        }
    }
}
