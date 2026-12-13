//! The routed experts on a machine that cannot hold them all: an arena of slots in one buffer the graphics
//! processor reads, each slot one expert of one layer (its gate, up and down rows as the file has them, each
//! part from the page it begins in), a map from (layer, expert) to slot, the slot unused longest given up
//! for an expert that is not there, and that expert read from the file past the system's cache, straight
//! into the slot, by a few threads at once. A slot holds the file's bytes unchanged, so the kernels read an
//! expert in the arena exactly as they read it in the file: only the place differs (`Place`).
//! (An arena of slots filled by uncached reads with a map the expert kernels go by is how Strata's Mac
//! engine streams experts, engine/metal/src/engine/stream.h, MIT; this is our own code and has none of its
//! read-ahead, profile or hand-shake inside one command buffer.)
use flashnext::gguf::Model;
use metal::{Buffer, Device, MTLResourceOptions};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// A page of the arena and of a read: Apple's 16 KiB.
pub const PG: u64 = 16384;

/// One of an expert's three parts in a layer: which file, where the tensor begins, the bytes of one expert.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub shard: usize,
    pub at: u64,
    pub per: u64,
    pub kind: u32,
}

#[derive(Clone, Debug)]
pub struct Layer {
    /// gate, up, down
    pub parts: [Part; 3],
    pub class: usize,
}

/// Slots of one size: the layers whose experts take that many pages.
#[derive(Clone, Debug)]
pub struct Class {
    /// pages each part has room for (its bytes and a page more: a part begins anywhere in its first page)
    pub pages: [u64; 3],
    pub slot: u64,
    pub base: u64,
    pub n: usize,
    pub first: usize,
    pub layers: usize,
}

/// Where an expert's parts lie in the arena's buffer, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

struct Job {
    shard: usize,
    off: u64,
    len: usize,
    dst: usize,
    slot: u32,
}

pub struct Arena {
    /// None: an arena on paper, for counting what a size would miss
    pub buf: Option<Buffer>,
    pub layers: Vec<Layer>,
    pub classes: Vec<Class>,
    pub bytes: u64,
    map: HashMap<(u16, u16), u32>,
    /// a slot's (layer, expert) and when it was last asked for
    slots: Vec<(Option<(u16, u16)>, u64)>,
    lru: Vec<BTreeSet<(u64, u32)>>,
    clock: u64,
    tx: Option<Sender<Job>>,
    done: Option<Receiver<Result<u32, String>>>,
    /// slots whose bytes are still being read, and how many reads each waits for (an expert asked for ahead of
    /// its use: `prefetch`): nobody may use or give up such a slot until they are done
    flying: HashMap<u32, u16>,
    pub lookups: u64,
    pub hits: u64,
    pub read_bytes: u64,
    pub read_s: f64,
    pub reads: u64,
    /// (layer x experts + expert) -> slot, or all ones: kept for the graphics processor's own look-ups in memory
    /// the engine gives (null: not kept)
    pub smap: *mut u32,
    /// a layer's experts (512 in Flash-Next, 256 in Qwen4)
    pub n_exp: usize,
}

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn mincore(addr: *const u8, len: usize, vec: *mut u8) -> i32;
}

/// How many of the pages of `bytes` (a stretch of a mapped file) the system has in memory now. A read "past
/// the cache" is still answered from the cache when the pages are there, so a reading time means the SSD's
/// only for a stretch of which this says none.
pub fn in_memory(bytes: &[u8]) -> (usize, usize) {
    let first = bytes.as_ptr() as usize & !(PG as usize - 1);
    let len = (bytes.as_ptr() as usize + bytes.len() - first).next_multiple_of(PG as usize);
    let mut v = vec![0u8; len / PG as usize];
    // SAFETY: the stretch lies in a mapping, and the list has a byte for each of its pages
    if unsafe { mincore(first as *const u8, len, v.as_mut_ptr()) } != 0 {
        return (v.len(), v.len());
    }
    (v.iter().filter(|b| **b & 1 != 0).count(), v.len())
}

/// Whether the engine reads the file's drafting block (the block after the model's own that guesses the token
/// after the next: llama.cpp's MTP): where the file has one (Qwen4's; Flash-Next's has none), unless FN_MTP=0.
/// (Replies the same bit for bit; on the M3 Ultra 12 chats 87 → 98 tok/s, the M5 Max 114 → 126.)
pub fn drafts(m: &Model) -> bool {
    let n = flashnext::refmodel::n_layer(m);
    std::env::var("FN_MTP").map_or(true, |v| v != "0") && m.tensor(&format!("blk.{n}.nextn.eh_proj.weight")).is_some()
}
/// The blocks whose experts the arena holds: the model's, and the drafting block (`drafts`).
pub fn blocks(m: &Model) -> usize {
    flashnext::refmodel::n_layer(m) + drafts(m) as usize
}

/// The layers' expert tensors and the classes of slot for an arena of `budget` bytes: every layer gets room
/// for the same number of its experts.
pub fn plan(m: &Model, budget: u64) -> (Vec<Layer>, Vec<Class>) {
    let n_layer = blocks(m);
    let n_exp = m.uint("qwen4exp.expert_count").expect("the model's experts") as u64;
    let mut layers = Vec::new();
    let mut classes: Vec<Class> = Vec::new();
    for l in 0..n_layer {
        let part = |what: &str| {
            let t = m.tensor(&format!("blk.{l}.ffn_{what}_exps.weight")).unwrap_or_else(|| panic!("no {what} experts in layer {l}"));
            assert!(t.bytes as u64 % n_exp == 0 && *t.dims.last().unwrap() as u64 == n_exp);
            Part { shard: t.shard, at: t.at as u64, per: t.bytes as u64 / n_exp, kind: t.kind }
        };
        let parts = [part("gate"), part("up"), part("down")];
        let pages = [0, 1, 2].map(|i| parts[i].per.div_ceil(PG) + 1);
        let class = classes.iter().position(|c| c.pages == pages).unwrap_or_else(|| {
            classes.push(Class { pages, slot: pages.iter().sum::<u64>() * PG, base: 0, n: 0, first: 0, layers: 0 });
            classes.len() - 1
        });
        classes[class].layers += 1;
        layers.push(Layer { parts, class });
    }
    let a_layer: u64 = layers.iter().map(|l| classes[l.class].slot).sum();
    let per_layer = budget as f64 / a_layer as f64;
    let (mut base, mut first) = (0u64, 0usize);
    for c in &mut classes {
        c.n = ((per_layer * c.layers as f64) as usize).max(16);
        (c.base, c.first) = (base, first);
        base += c.n as u64 * c.slot;
        first += c.n;
    }
    (layers, classes)
}

/// The bytes of an arena with a slot for every expert of every block (slots as `plan` lays them out).
pub fn whole_bytes(m: &Model) -> u64 {
    let n_exp = m.uint("qwen4exp.expert_count").expect("the model's experts");
    let (layers, classes) = plan(m, 0);
    n_exp * layers.iter().map(|l| classes[l.class].slot).sum::<u64>()
}

impl Arena {
    /// An arena of about `budget` bytes for the model's experts. `dev` None: on paper only.
    pub fn new(dev: Option<&Device>, m: &Model, budget: u64, threads: usize) -> Arena {
        // (FN_READERS: so many readers instead)
        let threads = std::env::var("FN_READERS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(threads);
        let (layers, classes) = plan(m, budget);
        let bytes: u64 = classes.iter().map(|c| c.n as u64 * c.slot).sum();
        let n: usize = classes.iter().map(|c| c.n).sum();
        let buf = dev.map(|d| {
            let b = d.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
            assert!(b.length() == bytes, "the graphics processor gave no buffer of {bytes} bytes");
            b
        });
        let mut lru = vec![BTreeSet::new(); classes.len()];
        for (ci, c) in classes.iter().enumerate() {
            for s in c.first..c.first + c.n {
                lru[ci].insert((0u64, s as u32));
            }
        }
        let (mut tx, mut done) = (None, None);
        if buf.is_some() {
            // the files once more, their reads past the system's cache (F_NOCACHE = 48): an expert read into
            // the arena is not kept a second time by the system
            let files: Arc<Vec<File>> = Arc::new(m.shards.iter().map(|s| {
                let f = File::open(&s.path).unwrap_or_else(|e| panic!("{}: {e}", s.path));
                // SAFETY: a file we hold open, and a flag that takes one number
                // (FN_CACHE=1: through the system's cache, which then keeps what the arena gives up while the
                // machine has memory to spare: an expert that comes back is copied from memory, not read)
                if std::env::var("FN_CACHE").map_or(true, |v| v != "1") {
                    assert!(unsafe { fcntl(f.as_raw_fd(), 48, 1) } == 0, "{}: reads past the cache were refused", s.path);
                }
                f
            }).collect());
            let (jtx, jrx) = channel::<Job>();
            let (dtx, drx) = channel::<Result<u32, String>>();
            let jrx = Arc::new(Mutex::new(jrx));
            for _ in 0..threads.max(1) {
                let (jrx, dtx, files) = (jrx.clone(), dtx.clone(), files.clone());
                std::thread::spawn(move || loop {
                    let job = match jrx.lock().unwrap().recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    };
                    // SAFETY: the place is a slot's part in the arena's buffer, which outlives the readers'
                    // work (the arena waits for every read it asks for), and no one else touches the slot
                    let dst = unsafe { std::slice::from_raw_parts_mut(job.dst as *mut u8, job.len) };
                    let r = files[job.shard].read_exact_at(dst, job.off).map(|_| job.slot).map_err(|e| e.to_string());
                    if dtx.send(r).is_err() {
                        return;
                    }
                });
            }
            (tx, done) = (Some(jtx), Some(drx));
        }
        let n_exp = m.uint("qwen4exp.expert_count").expect("the model's experts") as usize;
        Arena { buf, layers, classes, bytes, map: HashMap::new(), slots: vec![(None, 0); n], lru, clock: 0, tx, done, flying: HashMap::new(), lookups: 0, hits: 0, read_bytes: 0, read_s: 0.0, reads: 0, smap: std::ptr::null_mut(), n_exp }
    }

    /// The experts `ids` of layer `l`, brought in if they are not there: where each lies, and how many were read.
    pub fn ensure(&mut self, l: usize, ids: &[u32]) -> (Vec<Place>, usize) {
        self.ensure_with(l, ids, None)
    }

    /// `ensure`, with something to do over and over while the readers read (the engine keeps the graphics
    /// processor at work with it: left alone for a millisecond, it takes a millisecond more over its next orders).
    pub fn ensure_with(&mut self, l: usize, ids: &[u32], idle: Option<&dyn Fn()>) -> (Vec<Place>, usize) {
        self.ensure_how(l, ids, idle, true)
    }

    /// These experts of layer `l` asked for ahead of their use: those not there are being read when this
    /// returns (how many: the count), while the caller goes on with other work. `ensure` of any of them waits
    /// for its bytes; a slot being read is never given up.
    pub fn prefetch(&mut self, l: usize, ids: &[u32]) -> usize {
        self.ensure_how(l, ids, None, false).1
    }

    /// How many experts are in the arena (read, or being read).
    pub fn held(&self) -> usize {
        self.map.len()
    }

    /// The experts of layer `l` not in the arena (nor being read).
    pub fn missing(&self, l: usize) -> Vec<u32> {
        (0..self.n_exp as u32).filter(|e| !self.map.contains_key(&(l as u16, *e as u16))).collect()
    }

    /// How many slots are still being read into.
    pub fn flying_len(&self) -> usize {
        self.flying.len()
    }

    /// Every read asked for is done.
    pub fn settle_all(&mut self) {
        while !self.flying.is_empty() {
            let r = self.done.as_ref().unwrap().recv().expect("the readers");
            self.landed(r);
        }
    }

    fn landed(&mut self, r: Result<u32, String>) {
        let s = r.unwrap_or_else(|e| panic!("an expert could not be read: {e}"));
        match self.flying.get_mut(&s) {
            Some(n) if *n > 1 => *n -= 1,
            _ => {
                self.flying.remove(&s);
            }
        }
    }

    fn ensure_how(&mut self, l: usize, ids: &[u32], idle: Option<&dyn Fn()>, wait: bool) -> (Vec<Place>, usize) {
        self.clock += 1;
        let (now, ci) = (self.clock, self.layers[l].class);
        let c = self.classes[ci].clone();
        assert!(ids.len() <= c.n, "an arena with {} slots for a layer's {} experts", c.n, ids.len());
        // (an expert past the model's count would take another layer's place in the map the graphics processor reads)
        assert!(ids.iter().all(|e| (*e as usize) < self.n_exp), "experts past the layer's {}: {ids:?}", self.n_exp);
        let mut places = Vec::with_capacity(ids.len());
        let (mut jobs, mut missed, mut asked) = (0usize, 0usize, 0u64);
        let t = std::time::Instant::now();
        for &e in ids {
            self.lookups += 1;
            let key = (l as u16, e as u16);
            let s = match self.map.get(&key).copied() {
                Some(s) => {
                    self.hits += 1;
                    self.lru[ci].remove(&(self.slots[s as usize].1, s));
                    s
                }
                None => {
                    // the slot of this size unused longest (never one asked for in this call: those are no longer in
                    // the list; nor one whose bytes are still being read)
                    let (was, s) = loop {
                        if let Some(v) = self.lru[ci].iter().find(|(_, s)| !self.flying.contains_key(s)).copied() {
                            break v;
                        }
                        // (every slot left of this size is still being read into: one of them lands first)
                        assert!(!self.flying.is_empty(), "an arena with no slot of this size to give up");
                        let r = self.done.as_ref().unwrap().recv().expect("the readers");
                        self.landed(r);
                    };
                    self.lru[ci].remove(&(was, s));
                    if let Some(old) = self.slots[s as usize].0.take() {
                        self.map.remove(&old);
                        self.mark(old, u32::MAX);
                    }
                    self.map.insert(key, s);
                    self.mark(key, s);
                    missed += 1;
                    s
                }
            };
            let fresh = self.slots[s as usize].0.is_none();
            self.slots[s as usize] = (Some(key), now);
            let slot0 = c.base + (s as usize - c.first) as u64 * c.slot;
            let mut place = [0u64; 3];
            let mut part0 = slot0;
            for (i, p) in self.layers[l].parts.iter().enumerate() {
                let off = p.at + e as u64 * p.per;
                let from = off & !(PG - 1);
                place[i] = part0 + (off - from);
                if fresh {
                    if let (Some(tx), Some(buf)) = (&self.tx, &self.buf) {
                        let len = (off - from + p.per).next_multiple_of(PG);
                        debug_assert!(len <= c.pages[i] * PG);
                        // (FN_PIECE: in pieces of so many bytes, one expert's reading shared among the readers;
                        // measured on the M5 Max, no faster writing — 35.9–36.5 tok/s against 36.6 whole — and a
                        // slower prompt, 190–246 against 257 tok/s at 672 tokens: whole parts unless said)
                        let piece = std::env::var("FN_PIECE").ok().and_then(|v| v.parse::<u64>().ok()).filter(|p| *p > 0).map_or(u64::MAX, |p| p.next_multiple_of(PG));
                        let mut at = 0u64;
                        while at < len {
                            let n = piece.min(len - at);
                            tx.send(Job { shard: p.shard, off: from + at, len: n as usize, dst: buf.contents() as usize + (part0 + at) as usize, slot: s }).expect("the readers");
                            *self.flying.entry(s).or_insert(0) += 1;
                            jobs += 1;
                            at += n;
                        }
                        asked += len;
                    }
                }
                part0 += c.pages[i] * PG;
            }
            places.push(Place { gate: place[0], up: place[1], down: place[2] });
        }
        // (asked for only now: a slot given up in this call is back in the list only after the call's own are safe)
        for &e in ids {
            let s = self.map[&(l as u16, e as u16)];
            self.lru[ci].insert((now, s));
        }
        if jobs > 0 {
            self.read_bytes += asked;
            self.reads += jobs as u64;
        }
        if !wait {
            return (places, missed);
        }
        // until none of these experts' bytes are still on their way (those asked for just now, and those asked
        // for ahead that have not landed yet)
        let mine: Vec<u32> = ids.iter().map(|e| self.map[&(l as u16, *e as u16)]).collect();
        let mut waited = false;
        while mine.iter().any(|s| self.flying.contains_key(s)) {
            waited = true;
            let rx = self.done.as_ref().unwrap();
            let r = match idle {
                Some(f) => match rx.try_recv() {
                    Ok(r) => r,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        f();
                        continue;
                    }
                    Err(e) => panic!("the readers: {e}"),
                },
                None => rx.recv().expect("the readers"),
            };
            self.landed(r);
        }
        if waited {
            self.read_s += t.elapsed().as_secs_f64();
        }
        (places, missed)
    }

    /// The arena as if it had served these pairs before, the first of the list asked for last (so that it is the
    /// last given up): a stand-in for a start from a profile of the most-used experts. Each size of slot takes
    /// as many of the list's as it has room for. The counts begin again after it.
    pub fn prefill(&mut self, most_used_first: &[(u16, u16)]) {
        let mut room: Vec<usize> = self.classes.iter().map(|c| c.n).collect();
        let mut kept = Vec::new();
        for (l, e) in most_used_first {
            let ci = self.layers[*l as usize].class;
            if room[ci] > 0 {
                room[ci] -= 1;
                kept.push((*l, *e));
            }
        }
        for (l, e) in kept.iter().rev() {
            self.ensure(*l as usize, &[*e as u32]);
        }
        (self.lookups, self.hits, self.read_bytes, self.read_s, self.reads) = (0, 0, 0, 0.0, 0);
    }

    fn mark(&self, key: (u16, u16), slot: u32) {
        if !self.smap.is_null() {
            // SAFETY: the engine gave memory for every (layer, expert), and the graphics processor is not at work
            unsafe { *self.smap.add(key.0 as usize * self.n_exp + key.1 as usize) = slot };
        }
    }

    /// These experts of layer `l` were used (found by the graphics processor's own look-up): they are the last
    /// to be given up. Those not there are passed over.
    pub fn touch(&mut self, l: usize, ids: &[u32]) {
        self.clock += 1;
        let (now, ci) = (self.clock, self.layers[l].class);
        for &e in ids {
            self.lookups += 1;
            if let Some(s) = self.map.get(&(l as u16, e as u16)).copied() {
                self.hits += 1;
                self.lru[ci].remove(&(self.slots[s as usize].1, s));
                self.slots[s as usize].1 = now;
                self.lru[ci].insert((now, s));
            }
        }
    }

    /// The share of the experts asked for that were there, in a hundred.
    pub fn hit_rate(&self) -> f64 {
        100.0 * self.hits as f64 / self.lookups.max(1) as f64
    }
    pub fn slots(&self) -> usize {
        self.slots.len()
    }
}
