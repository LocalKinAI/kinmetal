//! The other processors. Work is a range 0..n and a function of a piece of it; every processor takes
//! pieces until none are left. While a reply is being written they wait for work with their eyes open
//! (a product follows a product within microseconds); between replies they stop until called.
use alloc::vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use kinfer_core::model::Par;

extern "C" {
    fn _secondary();
}

const CPU_ON: u64 = 0xC400_0003;
const STACK: usize = 256 << 10;
const MOST: usize = 64;

/// How many other processors there are (started once, at the beginning).
static OTHERS: AtomicUsize = AtomicUsize::new(0);
static UP: AtomicUsize = AtomicUsize::new(0);
/// A reply is being written: wait for work without stopping.
static BUSY: AtomicBool = AtomicBool::new(false);

/// By itself in the processors' near memory: what one processor writes again and again must not sit
/// beside what the others only read, or every write takes the line away from them.
#[repr(align(128))]
pub struct Apart<T>(pub T);

// the work in hand: which (a number that grows), the function (a wide pointer in two halves), its range
// and the size of a piece; NEXT is (which << 32 | the next piece's start), DONE how much is finished
static WHICH: Apart<AtomicUsize> = Apart(AtomicUsize::new(0));
static F0: AtomicUsize = AtomicUsize::new(0);
static F1: AtomicUsize = AtomicUsize::new(0);
static N: AtomicUsize = AtomicUsize::new(0);
static PIECE: AtomicUsize = AtomicUsize::new(1);
static NEXT: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static DONE: Apart<AtomicUsize> = Apart(AtomicUsize::new(0));

type Work = dyn Fn(usize, usize) + Sync;

/// For whoever builds with `prof`: by processor, the pieces it took and the clock's counts it worked.
#[cfg(feature = "prof")]
pub static TOOK: [Apart<[AtomicU64; 2]>; 16] = [const { Apart([AtomicU64::new(0), AtomicU64::new(0)]) }; 16];
#[cfg(feature = "prof")]
pub static RUNS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn psci(function: u64, a: u64, b: u64, c: u64) -> i64 {
    let r: i64;
    unsafe { asm!("hvc #0", inout("x0") function => r, inout("x1") a => _, inout("x2") b => _, inout("x3") c => _, options(nomem, nostack)) };
    r
}

/// Start every other processor there is (asked one after another until the machine says there is no such).
pub fn start() {
    let mut called = 0;
    for i in 1..MOST {
        let stack = vec![0u8; STACK].leak();
        // 16 to a group, as QEMU's "virt" numbers them
        let name = (((i / 16) as u64) << 8) | (i % 16) as u64;
        if psci(CPU_ON, name, _secondary as *const () as usize as u64, stack.as_ptr() as u64 + STACK as u64) != 0 {
            break;
        }
        called += 1;
    }
    while UP.load(Acquire) < called {
        core::hint::spin_loop();
    }
    OTHERS.store(called, Release);
}

pub fn count() -> usize {
    1 + OTHERS.load(Relaxed)
}

/// A reply begins: the others are called and stay awake.
pub fn busy() {
    BUSY.store(true, SeqCst);
    crate::gic::call_others();
}

/// The reply is over: the others stop until called.
pub fn idle() {
    BUSY.store(false, SeqCst);
}

/// Pieces of the work `which` taken and done until there are none (or the work in hand is another).
fn take(_me: usize, which: usize, f: *const Work, n: usize, piece: usize) {
    loop {
        let cur = NEXT.0.load(Acquire);
        if (cur >> 32) as usize != which & 0xffff_ffff {
            return;
        }
        let from = (cur & 0xffff_ffff) as usize;
        if from >= n {
            return;
        }
        if NEXT.0.compare_exchange_weak(cur, cur + piece as u64, AcqRel, Relaxed).is_err() {
            continue;
        }
        let to = (from + piece).min(n);
        // SAFETY: a piece of work `which` was taken, so whoever gave the work out is still waiting for
        // it in `run`, and the function it lent is alive
        #[cfg(feature = "prof")]
        let t = crate::arch::ticks();
        unsafe { (*f)(from, to) };
        #[cfg(feature = "prof")]
        {
            TOOK[_me % 16].0[0].fetch_add(1, Relaxed);
            TOOK[_me % 16].0[1].fetch_add(crate::arch::ticks() - t, Relaxed);
        }
        DONE.0.fetch_add(to - from, Release);
    }
}

#[no_mangle]
pub extern "C" fn ksecondary() -> ! {
    crate::gic::init_processor();
    let mut seen = WHICH.0.load(Acquire);
    let me = UP.fetch_add(1, SeqCst) + 1;
    loop {
        let which = WHICH.0.load(Acquire);
        if which == seen {
            if BUSY.load(Relaxed) {
                core::hint::spin_loop();
            } else {
                crate::gic::wait();
            }
            continue;
        }
        let (f0, f1, n, piece) = (F0.load(Relaxed), F1.load(Relaxed), N.load(Relaxed), PIECE.load(Relaxed));
        if WHICH.0.load(Acquire) != which {
            continue; // it changed while being read
        }
        seen = which;
        // SAFETY: the two halves are a wide pointer taken apart in `run`
        let f: *const Work = unsafe { core::mem::transmute([f0, f1]) };
        take(me, which, f, n, piece);
    }
}

pub struct Cores;

impl Par for Cores {
    fn run(&self, n: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        let others = OTHERS.load(Relaxed);
        // as many pieces as are worth a processor's while, two a processor at most (so that one that
        // is late does not hold the others up for long)
        let pieces = (n / grain.max(1)).min((others + 1) * 2);
        if others == 0 || pieces < 2 || !BUSY.load(Relaxed) {
            return f(0, n);
        }
        let piece = n.div_ceil(pieces);
        let which = WHICH.0.load(Relaxed) + 1;
        // SAFETY: a wide pointer is two words
        let halves: [usize; 2] = unsafe { core::mem::transmute(f) };
        F0.store(halves[0], Relaxed);
        F1.store(halves[1], Relaxed);
        N.store(n, Relaxed);
        PIECE.store(piece, Relaxed);
        DONE.0.store(0, Relaxed);
        NEXT.0.store(((which & 0xffff_ffff) as u64) << 32, Release);
        WHICH.0.store(which, Release);
        // SAFETY: the same pointer put together again (its lifetime is this call: see `take`)
        #[cfg(feature = "prof")]
        let t = crate::arch::ticks();
        take(0, which, unsafe { core::mem::transmute::<[usize; 2], *const Work>(halves) }, n, piece);
        #[cfg(feature = "prof")]
        let t1 = crate::arch::ticks();
        while DONE.0.load(Acquire) < n {
            core::hint::spin_loop();
        }
        #[cfg(feature = "prof")]
        {
            RUNS[0].fetch_add(1, Relaxed);
            RUNS[1].fetch_add(t1 - t, Relaxed);
            RUNS[2].fetch_add(crate::arch::ticks() - t1, Relaxed);
        }
    }
}
