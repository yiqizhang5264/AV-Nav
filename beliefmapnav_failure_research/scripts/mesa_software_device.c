/* Select EGL_MESA_device_software for this offline replay process.
 * Habitat-Sim 0.2.5 otherwise chooses EGL device zero on this multi-device host.
 * The Mesa extension provides the device identity; no CUDA device or context is used.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef unsigned int EGLBoolean;
typedef void *EGLDevice;
typedef void (*Proc)(void);
typedef Proc (*Lookup)(const char *);
typedef EGLBoolean (*QueryDevices)(int, EGLDevice *, int *);
typedef const char *(*QueryString)(EGLDevice, int);

static EGLBoolean software_devices(int capacity, EGLDevice *devices, int *count) {
    Lookup real = (Lookup)dlsym(RTLD_NEXT, "eglGetProcAddress");
    if (!real || !count) return 0;
    QueryDevices list = (QueryDevices)real("eglQueryDevicesEXT");
    QueryString info = (QueryString)real("eglQueryDeviceStringEXT");
    EGLDevice available[64];
    int n = 0;
    if (!list || !info || !list(64, available, &n) || n >= 64) return 0;
    for (int i = 0; i < n; ++i) {
        const char *ext = info(available[i], 0x3055 /* EGL_EXTENSIONS */);
        if (ext && strstr(ext, "EGL_MESA_device_software")) {
            *count = 1;
            if (devices && capacity > 0) devices[0] = available[i];
            return 1;
        }
    }
    *count = 0;
    return 0;
}

Proc eglGetProcAddress(const char *name) {
    if (strcmp(name, "eglQueryDevicesEXT") == 0) return (Proc)&software_devices;
    Lookup real = (Lookup)dlsym(RTLD_NEXT, "eglGetProcAddress");
    return real ? real(name) : NULL;
}

