// The first instructions after power-on. One processor comes here (the others wait until they are called).
// In order: where to go when something goes wrong; floating point and vectors on; a stack; the zeroed part
// of memory zeroed; memory described to the processor (ordinary memory cached, devices not) — before any
// Rust, which may load a number from an odd address and may not do that on memory not yet described.
.section .text.boot, "ax"
.global _start
_start:
    adr     x1, vectors
    msr     vbar_el1, x1
    mov     x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb
    adrp    x1, __stack_top
    add     x1, x1, :lo12:__stack_top
    mov     sp, x1
    adrp    x1, __bss_start
    add     x1, x1, :lo12:__bss_start
    adrp    x2, __bss_end
    add     x2, x2, :lo12:__bss_end
1:  cmp     x1, x2
    b.hs    2f
    str     xzr, [x1], #8
    b       1b
2:  bl      memory_on
    bl      kmain
3:  wfi
    b       3b

// Another processor, called by the first (PSCI CPU_ON): its stack's top comes in x0. The same as the first
// but for the table, which is built already.
.global _secondary
_secondary:
    adr     x1, vectors
    msr     vbar_el1, x1
    mov     x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb
    mov     sp, x0
    bl      memory_registers
    bl      ksecondary
1:  wfi
    b       1b

// Every address is itself; one table of 512 entries of a gigabyte each: the first gigabyte devices (never
// run as code), the next 63 ordinary memory. 39 bits of address, 4 KiB pages.
memory_on:
    adrp    x1, l1_table
    add     x1, x1, :lo12:l1_table
    ldr     x2, =0x0060000000000405     // a block, accessed, attribute 1 (devices), never run
    str     x2, [x1]
    mov     x3, #1
1:  lsl     x4, x3, #30
    mov     x5, #0x701                  // a block, accessed, shared, attribute 0 (memory)
    orr     x4, x4, x5
    str     x4, [x1, x3, lsl #3]
    add     x3, x3, #1
    cmp     x3, #64
    b.lo    1b
memory_registers:
    adrp    x1, l1_table
    add     x1, x1, :lo12:l1_table
    ldr     x2, =0x04ff                 // attribute 0: memory, cached; attribute 1: devices
    msr     mair_el1, x2
    mrs     x2, id_aa64mmfr0_el1        // how wide a physical address is, 48 bits at most
    and     x2, x2, #0xf
    mov     x3, #5
    cmp     x2, x3
    csel    x2, x2, x3, ls
    ldr     x3, =0x803519               // 39 bits; table walks cached and shared; no second table
    orr     x3, x3, x2, lsl #32
    msr     tcr_el1, x3
    msr     ttbr0_el1, x1
    isb
    tlbi    vmalle1
    dsb     sy
    isb
    mrs     x2, sctlr_el1
    orr     x2, x2, #0x1                // translation on
    orr     x2, x2, #0x4                // data cache
    orr     x2, x2, #0x1000             // instruction cache
    msr     sctlr_el1, x2
    isb
    ret
    .ltorg

// Whatever goes wrong (a fault, an interrupt nobody asked for) comes here: said on the console, then off.
fault:
    mrs     x0, esr_el1
    mrs     x1, elr_el1
    mrs     x2, far_el1
    adrp    x3, __stack_top
    add     x3, x3, :lo12:__stack_top
    mov     sp, x3
    bl      kfault
1:  wfi
    b       1b

.balign 2048
vectors:
.rept 16
    .balign 128
    b       fault
.endr

.section .bss
.balign 4096
l1_table:
    .skip   4096
