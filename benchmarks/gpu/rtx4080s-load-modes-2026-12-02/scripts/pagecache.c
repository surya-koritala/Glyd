/* pagecache FILE...          each file's bytes and how many of them the page cache holds now (mincore), and the sum
 * pagecache --drop FILE...   the system told it need not keep the files' pages (posix_fadvise DONTNEED; clean pages no mapping holds go)
 * pagecache --warm FILE...   the files read whole, so that the page cache holds them
 * Reads only. Built in the CI image: gcc -O2 -o pagecache pagecache.c */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    int drop = argc > 1 && !strcmp(argv[1], "--drop"), warm = argc > 1 && !strcmp(argv[1], "--warm");
    long page = sysconf(_SC_PAGESIZE);
    unsigned long long all = 0, held = 0;
    for (int i = 1 + (drop || warm); i < argc; i++) {
        int fd = open(argv[i], O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) { perror(argv[i]); return 1; }
        if (drop) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); continue; }
        if (warm) {
            static char buf[1 << 22];
            while (read(fd, buf, sizeof buf) > 0) {}
            close(fd);
            continue;
        }
        if (st.st_size == 0) { close(fd); continue; }
        size_t pages = (st.st_size + page - 1) / page;
        void *m = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        unsigned char *v = malloc(pages);
        if (m == MAP_FAILED || !v || mincore(m, st.st_size, v) != 0) { perror("mincore"); return 1; }
        unsigned long long in = 0;
        for (size_t p = 0; p < pages; p++) in += v[p] & 1;
        printf("%s: %lld bytes, %llu in the page cache\n", argv[i], (long long)st.st_size, in * page > (unsigned long long)st.st_size ? (unsigned long long)st.st_size : in * page);
        all += st.st_size; held += in * page > (unsigned long long)st.st_size ? (unsigned long long)st.st_size : in * page;
        munmap(m, st.st_size); free(v); close(fd);
    }
    if (!drop && !warm) printf("total: %llu bytes, %llu in the page cache\n", all, held);
    return 0;
}
