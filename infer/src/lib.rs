//! The part of kinfer-bare that is a model: a GGUF file read where it lies, its tokenizer, and the
//! transformer run on the processor. No operating system under it: memory to allocate from is all it asks.
#![no_std]

extern crate alloc;

pub mod api;
pub mod gguf;
pub mod json;
pub mod model;
pub mod num;
pub mod tok;
pub mod uni;
