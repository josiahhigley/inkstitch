/* Authors: see git history
 *
 * Copyright (c) 2026 Authors
 * Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.
 *
 * The program inside Stitchwell.app: runs "python -m stitchwell" in its own process.  If the app started a separate
 * Python, the Dock, the menu bar and the questions about folders and USB sticks would all be about "Python".
 *
 * build_launcher.sh turns this into the file "launcher", which is part of the repository because Macs have no compiler.
 * It uses structures of Python 3.12, so a newer Python needs a new launcher.
 */

#include <Python.h>

#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if PY_VERSION_HEX < 0x030C0000 || PY_VERSION_HEX >= 0x030D0000
#error "The app contains Python 3.12"
#endif

#ifdef __APPLE__
#include <mach-o/dyld.h>
#define LIBPYTHON "libpython3.12.dylib"
#else
/* only for tests of the installer */
#define LIBPYTHON "libpython3.12.so.1.0"
#endif

static void fail(const char *what, const char *detail)
{
    fprintf(stderr, "Stitchwell: %s %s\n", what, detail ? detail : "");

    const char *home = getenv("HOME");
    char path[PATH_MAX];
    if (home) {
#ifdef __APPLE__
        snprintf(path, sizeof path, "%s/Library/Logs/Stitchwell", home);
        mkdir(path, 0755);
        snprintf(path, sizeof path, "%s/Library/Logs/Stitchwell/launcher.log", home);
#else
        snprintf(path, sizeof path, "%s/stitchwell-launcher.log", home);
#endif
        FILE *log = fopen(path, "a");
        if (log) {
            fprintf(log, "%s %s\n", what, detail ? detail : "");
            fclose(log);
        }
    }

#ifdef __APPLE__
    /* Looked up at run time, so that this file can be compiled without the macOS SDK. */
    void *cf = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_NOW);
    if (cf && !getenv("STITCHWELL_QUIET")) {
        const void *(*string)(const void *, const char *, uint32_t) =
            (const void *(*)(const void *, const char *, uint32_t))dlsym(cf, "CFStringCreateWithCString");
        int32_t (*alert)(double, unsigned long, const void *, const void *, const void *, const void *, const void *,
                         const void *, const void *, const void *, unsigned long *) =
            (int32_t (*)(double, unsigned long, const void *, const void *, const void *, const void *, const void *,
                         const void *, const void *, const void *, unsigned long *))dlsym(cf, "CFUserNotificationDisplayAlert");
        const uint32_t utf8 = 0x08000100;
        unsigned long answer = 0;
        if (string && alert)
            alert(0, 0, NULL, NULL, NULL, string(NULL, "Stitchwell can't start", utf8),
                  string(NULL, "Something in the app is missing or damaged. Please install Stitchwell again. "
                               "Your projects are safe, they are not part of the app.", utf8),
                  string(NULL, "OK", utf8), NULL, NULL, &answer);
    }
#endif
    exit(1);
}

static void *library;

static void *find(const char *name)
{
    void *function = dlsym(library, name);
    if (!function)
        fail("Missing in Python:", name);
    return function;
}

/* Use a function of the library which was opened at run time */
#define PY(name) ((__typeof__(&name))find(#name))

static void check(PyStatus status)
{
    if (PY(PyStatus_Exception)(status)) {
        if (PY(PyStatus_IsExit)(status))
            exit(status.exitcode);
        fail("Python did not start:", status.err_msg);
    }
}

static void find_program(char *program)
{
    char path[PATH_MAX] = "";
#ifdef __APPLE__
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size) != 0)
        fail("The path of the app is too long", NULL);
#else
    if (readlink("/proc/self/exe", path, sizeof path - 1) < 0)
        fail("The app can't find itself", NULL);
#endif
    if (!realpath(path, program))
        fail("The app can't find itself:", path);
}

static void add_path(PyConfig *config, const char *home, const char *folder)
{
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/%s", home, folder);
    wchar_t *wide = PY(Py_DecodeLocale)(path, NULL);
    if (!wide)
        fail("The path of the app can't be read:", path);
    check(PY(PyWideStringList_Append)(&config->module_search_paths, wide));
}

int main(int argc, char **argv)
{
    char program[PATH_MAX], resources[PATH_MAX], path[PATH_MAX];
    find_program(program);
    snprintf(resources, sizeof resources, "%s", program);
    /* Stitchwell.app/Contents/MacOS/Stitchwell -> Stitchwell.app/Contents/Resources */
    for (int i = 0; i < 2; i++) {
        char *slash = strrchr(resources, '/');
        if (!slash)
            fail("The app is not complete:", program);
        *slash = 0;
    }
    strncat(resources, "/Resources", sizeof resources - strlen(resources) - 1);

    /* The libraries of Python packages look for Python everywhere in the process, so it has to be global. */
    snprintf(path, sizeof path, "%s/python/lib/%s", resources, LIBPYTHON);
    library = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!library)
        fail("Python can't be loaded:", dlerror());

    /* "-c", "-m", "-I", ...: Python wants to start another Python for work in the background.  Options of the app start
     * with two dashes, and old versions of macOS add "-psn_...". */
    int as_python = argc > 1 && argv[1][0] == '-' && argv[1][1] && argv[1][1] != '-' && strncmp(argv[1], "-psn", 4) != 0;

    PyPreConfig before;
    PY(PyPreConfig_InitIsolatedConfig)(&before);
    before.utf8_mode = 1;
    check(PY(Py_PreInitialize)(&before));

    PyConfig config;
    PY(PyConfig_InitIsolatedConfig)(&config);
    /* Writing into the app would break its signature. */
    config.write_bytecode = 0;
    config.install_signal_handlers = 1;
    config.parse_argv = as_python;
    check(PY(PyConfig_SetBytesString)(&config, &config.program_name, program));
    check(PY(PyConfig_SetBytesString)(&config, &config.executable, program));
    snprintf(path, sizeof path, "%s/python", resources);
    check(PY(PyConfig_SetBytesString)(&config, &config.home, path));
    config.module_search_paths_set = 1;
    add_path(&config, resources, "app");
    add_path(&config, resources, "python/lib/python3.12");
    add_path(&config, resources, "python/lib/python3.12/lib-dynload");
    add_path(&config, resources, "python/lib/python3.12/site-packages");
    check(PY(PyConfig_SetBytesArgv)(&config, argc, argv));
    if (!as_python)
        check(PY(PyConfig_SetBytesString)(&config, &config.run_module, "stitchwell"));

    check(PY(Py_InitializeFromConfig)(&config));
    PY(PyConfig_Clear)(&config);
    return PY(Py_RunMain)();
}
