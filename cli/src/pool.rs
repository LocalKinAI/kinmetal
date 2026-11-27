//! Several threads of the ordinary system doing what the kernel's processors do (kernel/src/smp.rs): work
//! is a range and a function of a piece of it, taken piece by piece until none is left. For checking how
//! the model part does with several processors when there is a system under it.   KCORE_THREADS=n
use kinfer_core::model::Par;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

#[repr(align(128))]
struct Apart<T>(T);

static OTHERS: AtomicUsize = AtomicUsize::new(0);
static WHICH: Apart<AtomicUsize> = Apart(AtomicUsize::new(0));
static F0: AtomicUsize = AtomicUsize::new(0);
static F1: AtomicUsize = AtomicUsize::new(0);
static N: AtomicUsize = AtomicUsize::new(0);
static PIECE: AtomicUsize = AtomicUsize::new(1);
static NEXT: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static DONE: Apart<AtomicUsize> = Apart(AtomicUsize::new(0));

type Work = dyn Fn(usize, usize) + Sync;

fn take(which: usize, f: *const Work, n: usize, piece: usize) {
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
        // SAFETY: a piece of work `which` was taken, so `run` is still waiting for it and its function is alive
        unsafe { (*f)(from, to) };
        DONE.0.fetch_add(to - from, Release);
    }
}

/// `others` more threads, waiting for work with their eyes open for as long as the program runs.
pub fn start(others: usize) {
    for _ in 0..others {
        std::thread::spawn(|| {
            let mut seen = 0;
            loop {
                let which = WHICH.0.load(Acquire);
                if which == seen {
                    std::hint::spin_loop();
                    continue;
                }
                let (f0, f1, n, piece) = (F0.load(Relaxed), F1.load(Relaxed), N.load(Relaxed), PIECE.load(Relaxed));
                if WHICH.0.load(Acquire) != which {
                    continue;
                }
                seen = which;
                // SAFETY: the two halves are a wide pointer taken apart in `run`
                let f: *const Work = unsafe { std::mem::transmute([f0, f1]) };
                take(which, f, n, piece);
            }
        });
    }
    OTHERS.store(others, Release);
}

pub struct Pool;

impl Par for Pool {
    fn run(&self, n: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        let others = OTHERS.load(Relaxed);
        let pieces = (n / grain.max(1)).min((others + 1) * 2);
        if others == 0 || pieces < 2 {
            return f(0, n);
        }
        let piece = n.div_ceil(pieces);
        let which = WHICH.0.load(Relaxed) + 1;
        // SAFETY: a wide pointer is two words
        let halves: [usize; 2] = unsafe { std::mem::transmute(f) };
        F0.store(halves[0], Relaxed);
        F1.store(halves[1], Relaxed);
        N.store(n, Relaxed);
        PIECE.store(piece, Relaxed);
        DONE.0.store(0, Relaxed);
        NEXT.0.store(((which & 0xffff_ffff) as u64) << 32, Release);
        WHICH.0.store(which, Release);
        take(which, unsafe { std::mem::transmute::<[usize; 2], *const Work>(halves) }, n, piece);
        while DONE.0.load(Acquire) < n {
            std::hint::spin_loop();
        }
    }
}
