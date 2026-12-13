// LD_PRELOAD shim: count GOMP_parallel calls per outlined function, print at exit.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <stdint.h>
#define MAXF 512
static void *fns[MAXF]; static unsigned long cnt[MAXF]; static int nf;
typedef void (*par_t)(void (*)(void *), void *, unsigned, unsigned);
void GOMP_parallel(void (*fn)(void *), void *data, unsigned nt, unsigned flags) {
  static par_t real; if (!real) real = (par_t)dlsym(RTLD_NEXT, "GOMP_parallel");
  int k; for (k = 0; k < nf && fns[k] != (void *)fn; k++);
  if (k == nf && nf < MAXF) fns[nf++] = (void *)fn;
  if (k < MAXF) __atomic_add_fetch(&cnt[k], 1, __ATOMIC_RELAXED);
  real(fn, data, nt, flags);
}
__attribute__((destructor)) static void report(void) {
  FILE *f = fopen("gomp_counts.txt", "w"); if (!f) return;
  for (int k = 0; k < nf; k++) {
    Dl_info info; struct link_map *lm = NULL;
    dladdr1(fns[k], &info, (void **)&lm, RTLD_DL_LINKMAP);
    fprintf(f, "%lu 0x%lx %s\n", cnt[k], (unsigned long)((uintptr_t)fns[k] - (lm ? lm->l_addr : 0)), info.dli_fname ? info.dli_fname : "?");
  }
  fclose(f);
}
