//! The serial line (a PL011 at 0x0900_0000 on QEMU's "virt" machine): the console.
use crate::mmio;
use core::fmt;

const BASE: usize = 0x0900_0000;
const DR: usize = BASE;
const FR: usize = BASE + 0x18;
const TX_FULL: u32 = 1 << 5;
const RX_EMPTY: u32 = 1 << 4;

pub fn put(b: u8) {
    while mmio::r32(FR) & TX_FULL != 0 {}
    mmio::w32(DR, b as u32);
}

/// A byte typed on the line, when there is one.
pub fn get() -> Option<u8> {
    if mmio::r32(FR) & RX_EMPTY != 0 {
        None
    } else {
        Some(mmio::r32(DR) as u8)
    }
}

/// A byte arriving raises the line's interrupt (which wakes a stopped processor).
pub fn wake_on_keys() {
    mmio::w32(BASE + 0x38, 1 << 4);
}

pub struct Console;

impl fmt::Write for Console {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                put(b'\r');
            }
            put(b);
        }
        Ok(())
    }
}

#[macro_export]
macro_rules! print {
    ($($a:tt)*) => {{ use core::fmt::Write; let _ = write!($crate::uart::Console, $($a)*); }};
}
#[macro_export]
macro_rules! println {
    () => { $crate::print!("\n") };
    ($($a:tt)*) => {{ $crate::print!($($a)*); $crate::print!("\n"); }};
}
