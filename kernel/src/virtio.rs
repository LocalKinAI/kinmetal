//! The network card: a virtio network device on QEMU "virt"'s memory-mapped slots (32 of them from
//! 0x0a00_0000, the modern register layout). Two rings of 64 buffers, one for frames coming in, one for
//! frames going out; nothing clever (no offloads, one buffer a frame).
use alloc::alloc::{alloc_zeroed, Layout};
use alloc::vec::Vec;
use core::sync::atomic::{fence, Ordering::SeqCst};

const SLOTS: usize = 32;
const BASE: usize = 0x0a00_0000;
const STEP: usize = 0x200;
const N: usize = 64;
const BUF: usize = 2048;
/// What the device puts before every frame (and wants before ours).
pub const HDR: usize = 12;

#[repr(C)]
#[derive(Clone, Copy)]
struct Desc {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}
#[repr(C)]
struct Avail {
    flags: u16,
    idx: u16,
    ring: [u16; N],
    used_event: u16,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct UsedElem {
    id: u32,
    len: u32,
}
#[repr(C)]
struct Used {
    flags: u16,
    idx: u16,
    ring: [UsedElem; N],
    avail_event: u16,
}

struct Queue {
    desc: *mut Desc,
    avail: *mut Avail,
    used: *mut Used,
    bufs: *mut u8,
    seen: u16,
}

fn page<T>(bytes: usize) -> *mut T {
    // SAFETY: a size that is not zero, a power of two for the alignment
    unsafe { alloc_zeroed(Layout::from_size_align(bytes.max(1), 4096).unwrap()) as *mut T }
}

impl Queue {
    fn new() -> Queue {
        Queue { desc: page(N * 16), avail: page(core::mem::size_of::<Avail>()), used: page(core::mem::size_of::<Used>()), bufs: page(N * BUF), seen: 0 }
    }
    fn buf(&self, id: u16) -> *mut u8 {
        unsafe { self.bufs.add(id as usize * BUF) }
    }
    /// Hand buffer `id` (its first `len` bytes; `device_writes`: for the device to fill) to the device.
    fn give(&mut self, id: u16, len: usize, device_writes: bool) {
        unsafe {
            self.desc.add(id as usize).write_volatile(Desc { addr: self.buf(id) as u64, len: len as u32, flags: if device_writes { 2 } else { 0 }, next: 0 });
            let idx = core::ptr::addr_of!((*self.avail).idx).read_volatile();
            core::ptr::addr_of_mut!((*self.avail).ring[idx as usize % N]).write_volatile(id);
            fence(SeqCst);
            core::ptr::addr_of_mut!((*self.avail).idx).write_volatile(idx.wrapping_add(1));
            fence(SeqCst);
        }
    }
    /// The next buffer the device is done with: (which, how many bytes it wrote).
    fn back(&mut self) -> Option<(u16, usize)> {
        unsafe {
            fence(SeqCst);
            if core::ptr::addr_of!((*self.used).idx).read_volatile() == self.seen {
                return None;
            }
            let e = core::ptr::addr_of!((*self.used).ring[self.seen as usize % N]).read_volatile();
            self.seen = self.seen.wrapping_add(1);
            Some((e.id as u16, e.len as usize))
        }
    }
}

pub struct Net {
    base: usize,
    /// its interrupt's number at the controller
    pub irq: usize,
    pub mac: [u8; 6],
    rx: Queue,
    tx: Queue,
    tx_free: Vec<u16>,
}

use crate::mmio::{r32 as r, w32 as w};

impl Net {
    /// The network card, if the machine has one (and it speaks the modern layout).
    pub fn find() -> Option<Net> {
        for slot in 0..SLOTS {
            let base = BASE + slot * STEP;
            if r(base) == 0x7472_6976 && r(base + 4) == 2 && r(base + 8) == 1 {
                return Net::start(base, 48 + slot);
            }
        }
        None
    }

    fn start(base: usize, irq: usize) -> Option<Net> {
        w(base + 0x70, 0);
        w(base + 0x70, 1);
        w(base + 0x70, 1 | 2);
        // what we take of what it offers: its own address (bit 5), the modern layout (bit 32)
        w(base + 0x24, 0);
        w(base + 0x20, 1 << 5);
        w(base + 0x24, 1);
        w(base + 0x20, 1);
        w(base + 0x70, 1 | 2 | 8);
        if r(base + 0x70) & 8 == 0 {
            return None;
        }
        let mut net = Net { base, irq, mac: [0; 6], rx: Queue::new(), tx: Queue::new(), tx_free: (0..N as u16).collect() };
        for (i, q) in [&net.rx, &net.tx].into_iter().enumerate() {
            w(base + 0x30, i as u32);
            if (r(base + 0x34) as usize) < N {
                return None;
            }
            w(base + 0x38, N as u32);
            for (reg, at) in [(0x80, q.desc as u64), (0x90, q.avail as u64), (0xa0, q.used as u64)] {
                w(base + reg, at as u32);
                w(base + reg + 4, (at >> 32) as u32);
            }
            w(base + 0x44, 1);
        }
        // frames going out: no interrupt when one is sent
        unsafe { core::ptr::addr_of_mut!((*net.tx.avail).flags).write_volatile(1) };
        for i in 0..6 {
            net.mac[i] = crate::mmio::r8(base + 0x100 + i);
        }
        w(base + 0x70, 1 | 2 | 8 | 4);
        for id in 0..N as u16 {
            net.rx.give(id, BUF, true);
        }
        w(base + 0x50, 0);
        Some(net)
    }

    /// Tell the device its interrupt was seen (it holds the line up until told).
    pub fn seen(&self) {
        let s = r(self.base + 0x60);
        if s != 0 {
            w(self.base + 0x64, s);
        }
    }

    /// A frame that came in: (its buffer, its length).
    pub fn rx_next(&mut self) -> Option<(u16, usize)> {
        self.rx.back().map(|(id, len)| (id, len.saturating_sub(HDR).min(BUF - HDR)))
    }
    pub fn rx_frame(&self, id: u16, len: usize) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.rx.buf(id).add(HDR), len) }
    }
    /// The frame was read: its buffer goes back to the device.
    pub fn rx_done(&mut self, id: u16) {
        self.rx.give(id, BUF, true);
        w(self.base + 0x50, 0);
    }

    /// A buffer for a frame going out, when one is free.
    pub fn tx_take(&mut self) -> Option<u16> {
        while let Some((id, _)) = self.tx.back() {
            self.tx_free.push(id);
        }
        self.tx_free.pop()
    }
    pub fn tx_buf(&mut self, id: u16) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.tx.buf(id), BUF) }
    }
    pub fn tx_send(&mut self, id: u16, len: usize) {
        self.tx.give(id, len, false);
        w(self.base + 0x50, 1);
    }
}
