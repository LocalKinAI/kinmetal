/* The machine's memory begins at 1 GiB (QEMU "virt"); the kernel sits half a megabyte in, a megabyte of
   stack after it, and the heap from there. */
ENTRY(_start)
SECTIONS {
    . = 0x40080000;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    .rodata : ALIGN(4096) { *(.rodata .rodata.*) }
    .data : ALIGN(4096) { *(.data .data.*) }
    .bss : ALIGN(4096) {
        __bss_start = .;
        *(.bss .bss.*) *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    . = ALIGN(4096);
    __stack_bottom = .;
    . += 0x100000;
    __stack_top = .;
    __heap_start = .;
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) }
}
