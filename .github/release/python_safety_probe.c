/* Test-only sanitizer negative controls. Never link this file into an atune
 * artifact.
 * Build as a shared library for ctypes in the instrumented Python process, or
 * define ATUNE_SAFETY_STANDALONE for the compiler/runtime test. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#ifndef __has_feature
#define __has_feature(feature) 0
#endif
#if !__has_feature(address_sanitizer) && !defined(__SANITIZE_ADDRESS__)
#error "this test fixture requires AddressSanitizer instrumentation"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

NOINLINE int atune_safety_clean(void) {
    volatile unsigned char *allocation = malloc(16);
    if (allocation == NULL) {
        abort();
    }
    allocation[0] = 17;
    int value = allocation[0];
    free((void *)allocation);
    return value;
}

static NOINLINE void *leak_on_finished_thread(void *unused) {
    (void)unused;
    /* Volatile access keeps this intentionally leaked allocation observable. */
    volatile unsigned char *allocation = malloc(12345);
    if (allocation == NULL) {
        abort();
    }
    allocation[0] = 29;
    return NULL;
}

NOINLINE void atune_safety_leak(void) {
    /* A returned function can leave the lost pointer on the live main stack,
     * making LSan consider it reachable. A joined thread removes that root
     * without disabling stack scanning in the runtime being tested. */
    pthread_t thread;
    if (pthread_create(&thread, NULL, leak_on_finished_thread, NULL) != 0) {
        abort();
    }
    if (pthread_join(thread, NULL) != 0) {
        abort();
    }
}

NOINLINE int atune_safety_invalid_access(void) {
    volatile unsigned char *allocation = malloc(16);
    if (allocation == NULL) {
        abort();
    }
    allocation[0] = 37;
    free((void *)allocation);
    /* Deliberate use-after-free. This must fail in every accepted runtime. */
    return allocation[0];
}

#ifdef ATUNE_SAFETY_STANDALONE
int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    if (strcmp(argv[1], "clean") == 0) {
        if (atune_safety_clean() != 17) {
            return 3;
        }
        puts("clean control completed");
    } else if (strcmp(argv[1], "leak") == 0) {
        atune_safety_leak();
    } else if (strcmp(argv[1], "invalid-access") == 0) {
        return atune_safety_invalid_access();
    } else {
        return 2;
    }
    return 0;
}
#endif
