//! Memory handed out: from the end of the kernel upward, never taken back but for the piece handed out
//! last (a model is loaded once and stays; what comes and goes is small). Enough for now.
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

extern "C" {
    static __heap_start: u8;
}

pub struct Bump {
    next: AtomicUsize,
    end: AtomicUsize,
}

#[global_allocator]
pub static HEAP: Bump = Bump { next: AtomicUsize::new(0), end: AtomicUsize::new(0) };

/// The heap runs from the end of the kernel to `end`.
pub fn init(end: usize) {
    let start = &raw const __heap_start as usize;
    HEAP.next.store(start, Ordering::SeqCst);
    HEAP.end.store(end, Ordering::SeqCst);
}

pub fn used() -> usize {
    HEAP.next.load(Ordering::Relaxed) - (&raw const __heap_start as usize)
}

unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let mut cur = self.next.load(Ordering::Relaxed);
        loop {
            let at = (cur + layout.align() - 1) & !(layout.align() - 1);
            let after = at + layout.size();
            if after > self.end.load(Ordering::Relaxed) {
                return core::ptr::null_mut();
            }
            match self.next.compare_exchange_weak(cur, after, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_) => return at as *mut u8,
                Err(now) => cur = now,
            }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // the piece handed out last goes back; anything else stays
        let at = ptr as usize;
        let _ = self.next.compare_exchange(at + layout.size(), at, Ordering::SeqCst, Ordering::Relaxed);
    }
}
