/* This cluster's glibc (2.28) predates __libc_single_threaded (added in
 * glibc 2.32), which modern libstdc++ references as a versioned symbol for
 * a threading fast-path hint. The dynamic linker checks the GLIBC_2.32
 * *version tag* itself, not just the symbol name, so a plain LD_PRELOAD
 * definition isn't enough (already tested — fails identically). Using
 * glibc's own .symver mechanism to export this definition AS THE GLIBC_2.32
 * version of the symbol satisfies that version check. Value 0 = "assume
 * multi-threaded" (the safe default: always take the lock; this is a
 * performance hint only, never a correctness issue). */
__asm__(".symver __libc_single_threaded_shim,__libc_single_threaded@GLIBC_2.32");
int __libc_single_threaded_shim = 0;
