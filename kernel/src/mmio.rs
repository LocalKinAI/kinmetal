//! A device's registers read and written with the plainest instruction there is. Left to the compiler,
//! a loop over registers becomes a load that also moves its pointer, and whatever runs the machine
//! cannot tell what such an instruction wanted when it stops on it (QEMU with HVF gives up outright).
use core::arch::asm;

pub fn r32(at: usize) -> u32 {
    let v: u32;
    unsafe { asm!("ldr {v:w}, [{a}]", a = in(reg) at, v = out(reg) v, options(nostack, readonly)) };
    v
}
pub fn w32(at: usize, v: u32) {
    unsafe { asm!("str {v:w}, [{a}]", a = in(reg) at, v = in(reg) v, options(nostack)) };
}
pub fn r8(at: usize) -> u8 {
    let v: u32;
    unsafe { asm!("ldrb {v:w}, [{a}]", a = in(reg) at, v = out(reg) v, options(nostack, readonly)) };
    v as u8
}
pub fn r64(at: usize) -> u64 {
    let v: u64;
    unsafe { asm!("ldr {v}, [{a}]", a = in(reg) at, v = out(reg) v, options(nostack, readonly)) };
    v
}
pub fn w64(at: usize, v: u64) {
    unsafe { asm!("str {v}, [{a}]", a = in(reg) at, v = in(reg) v, options(nostack)) };
}
