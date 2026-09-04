/* Copyright 2026 TMLR Group
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Minimal empty-root launcher for one reviewed StaticX payload.
 *
 * Bubblewrap projects verified regular files with --ro-bind-data.  StaticX's
 * bootloader cannot resolve /proc/self/exe for that anonymous mount, so this
 * static launcher writes its link-time payload into a sealed anonymous memfd
 * and execs that descriptor.  ALPHAAPOLLO_STATICX_PROG_FD identifies the
 * inherited read-only descriptor to the reviewed StaticX bootloader delta, so
 * it can preserve a stable identity for the exact manifest-owned bytes without
 * creating a same-UID-replaceable pathname.
 */

#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

extern const unsigned char _binary_bundle_payload_start[];
extern const unsigned char _binary_bundle_payload_end[];
extern char **environ;

static const char failure[] = "alphaapollo release payload launch failed\n";

static void report_failure(void) {
    size_t offset = 0;
    while (offset < sizeof(failure) - 1) {
        ssize_t written = write(STDERR_FILENO, failure + offset,
                                sizeof(failure) - 1 - offset);
        if (written > 0) {
            offset += (size_t)written;
            continue;
        }
        if (written < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
}

static int write_all(int fd, const unsigned char *data, size_t size) {
    size_t offset = 0;
    while (offset < size) {
        ssize_t written = write(fd, data + offset, size - offset);
        if (written > 0) {
            offset += (size_t)written;
            continue;
        }
        if (written < 0 && errno == EINTR) {
            continue;
        }
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    (void)argc;
    char payload_path[64];
    char exec_fd_text[32];
    int payload_fd = -1;
    int exec_fd = -1;
    int saved_errno = 0;
    int path_length = 0;
    const int required_seals =
        F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
    const size_t payload_size =
        (size_t)(_binary_bundle_payload_end - _binary_bundle_payload_start);

    if (payload_size == 0 || prctl(PR_SET_DUMPABLE, 0) < 0) {
        goto fail;
    }
    payload_fd = memfd_create(
        "alphaapollo-release-payload", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (payload_fd < 0 || fchmod(payload_fd, 0400) < 0 ||
        write_all(payload_fd, _binary_bundle_payload_start, payload_size) < 0 ||
        fsync(payload_fd) < 0 || fchmod(payload_fd, 0500) < 0 ||
        fcntl(payload_fd, F_ADD_SEALS, required_seals) < 0 ||
        fcntl(payload_fd, F_GET_SEALS) != required_seals) {
        goto fail;
    }
    path_length = snprintf(payload_path, sizeof(payload_path),
                           "/proc/self/fd/%d", payload_fd);
    if (path_length <= 0 || (size_t)path_length >= sizeof(payload_path)) {
        errno = ENAMETOOLONG;
        goto fail;
    }
    exec_fd = open(payload_path, O_RDONLY | O_CLOEXEC);
    if (exec_fd < 0 || fcntl(exec_fd, F_GET_SEALS) != required_seals ||
        close(payload_fd) < 0) {
        goto fail;
    }
    payload_fd = -1;
    path_length = snprintf(exec_fd_text, sizeof(exec_fd_text), "%d", exec_fd);
    if (path_length <= 0 || (size_t)path_length >= sizeof(exec_fd_text)) {
        errno = ENAMETOOLONG;
        goto fail;
    }
    if (fcntl(exec_fd, F_SETFD, 0) < 0 ||
        setenv("ALPHAAPOLLO_STATICX_PROG_FD", exec_fd_text, 1) < 0) {
        goto fail;
    }
    (void)syscall(SYS_execveat, exec_fd, "", argv, environ, AT_EMPTY_PATH);

fail:
    saved_errno = errno;
    if (exec_fd >= 0) {
        (void)close(exec_fd);
    }
    if (payload_fd >= 0) {
        (void)close(payload_fd);
    }
    errno = saved_errno;
    report_failure();
    return 126;
}
