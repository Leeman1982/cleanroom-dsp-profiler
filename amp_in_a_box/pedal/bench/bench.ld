/* everything in one RAM region: the emulator maps 4 MB at 0x20000000 */
MEMORY { RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 4M }
ENTRY(_start)
SECTIONS {
  .text : { KEEP(*(.text._start)) *(.text*) *(.time_critical*) *(.rodata*) *(.glue_7*) } > RAM
  .init_array : { __init_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array)) __init_array_end = .; } > RAM
  .data : { *(.data*) } > RAM
  .bss (NOLOAD) : { . = ALIGN(4); __bss_start__ = .; *(.bss*) *(COMMON) . = ALIGN(4); __bss_end__ = .; } > RAM
  end = .; _end = .; __end__ = .;
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) }
}
