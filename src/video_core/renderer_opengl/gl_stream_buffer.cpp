// Copyright 2022 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef __OHOS__
#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include "common/logging/log.h"
#endif
#include "common/alignment.h"
#include "common/assert.h"
#include "common/microprofile.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_stream_buffer.h"

MICROPROFILE_DEFINE(OpenGL_StreamBuffer, "OpenGL", "Stream Buffer Orphaning",
                    MP_RGB(128, 128, 192));

namespace OpenGL {

#ifdef __OHOS__
namespace {

struct OhosRingFenceState {
    static constexpr std::size_t kNumSlices = 4;
    const OGLStreamBuffer* owner = nullptr;
    GLsizeiptr slice_size = 1;
    uint32_t dirty_mask = 0;
    std::array<GLsync, kNumSlices> fences{};

    void Init(const OGLStreamBuffer* buf, GLsizeiptr total_size) {
        owner = buf;
        slice_size = std::max<GLsizeiptr>(
            1, (total_size + static_cast<GLsizeiptr>(kNumSlices) - 1) /
                   static_cast<GLsizeiptr>(kNumSlices));
        dirty_mask = 0;
        fences.fill(nullptr);
    }

    void ReleaseFences() {
        for (GLsync& fence : fences) {
            if (fence != nullptr) {
                if (glIsSync(fence)) {
                    glDeleteSync(fence);
                }
                fence = nullptr;
            }
        }
        dirty_mask = 0;
        owner = nullptr;
    }

    uint32_t RangeMask(GLintptr offset, GLsizeiptr length) const {
        if (length <= 0) {
            return 0;
        }
        const std::size_t first = std::min<std::size_t>(
            static_cast<std::size_t>(offset / slice_size), kNumSlices - 1);
        const std::size_t last = std::min<std::size_t>(
            static_cast<std::size_t>((offset + length - 1) / slice_size), kNumSlices - 1);
        uint32_t mask = 0;
        for (std::size_t i = first; i <= last; ++i) {
            mask |= (1u << i);
        }
        return mask;
    }

    void FenceMask(uint32_t mask) {
        if (mask == 0) {
            return;
        }
        for (std::size_t i = 0; i < kNumSlices; ++i) {
            if ((mask & (1u << i)) != 0) {
                if (fences[i] != nullptr) {
                    glDeleteSync(fences[i]);
                }
                fences[i] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            }
        }
        dirty_mask &= ~mask;
        glFlush();
    }

    void WaitMask(uint32_t mask) {
        for (std::size_t i = 0; i < kNumSlices; ++i) {
            if ((mask & (1u << i)) != 0 && fences[i] != nullptr) {
                glClientWaitSync(fences[i], GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
                glDeleteSync(fences[i]);
                fences[i] = nullptr;
            }
        }
    }
};

std::mutex g_ohos_ring_mutex;
std::array<OhosRingFenceState, 16> g_ohos_ring_states{};
std::atomic<bool> g_ohos_logged_storage_mode{false};

OhosRingFenceState* RegisterOhosRingState(const OGLStreamBuffer* owner, GLsizeiptr total_size) {
    std::scoped_lock lock(g_ohos_ring_mutex);
    for (auto& slot : g_ohos_ring_states) {
        if (slot.owner == nullptr) {
            slot.Init(owner, total_size);
            return &slot;
        }
    }
    return nullptr;
}

OhosRingFenceState* FindOhosRingState(const OGLStreamBuffer* owner) {
    std::scoped_lock lock(g_ohos_ring_mutex);
    for (auto& slot : g_ohos_ring_states) {
        if (slot.owner == owner) {
            return &slot;
        }
    }
    return nullptr;
}

void UnregisterOhosRingState(const OGLStreamBuffer* owner) {
    std::scoped_lock lock(g_ohos_ring_mutex);
    for (auto& slot : g_ohos_ring_states) {
        if (slot.owner == owner) {
            slot.ReleaseFences();
            return;
        }
    }
}

} // namespace
#endif

OGLStreamBuffer::OGLStreamBuffer(Driver& driver, GLenum target, GLsizeiptr size,
                                 bool prefer_coherent)
    : gl_target(target), buffer_size(size) {
    gl_buffer.Create();
    glBindBuffer(gl_target, gl_buffer.handle);

    GLsizeiptr allocate_size = size;
    if (driver.HasBug(DriverBug::VertexArrayOutOfBound) && target == GL_ARRAY_BUFFER) {
        allocate_size *= 2;
    }

    if (GLAD_GL_ARB_buffer_storage) {
        persistent = true;
        coherent = prefer_coherent;
        GLbitfield flags =
            GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | (coherent ? GL_MAP_COHERENT_BIT : 0);
        glBufferStorage(gl_target, allocate_size, nullptr, flags);
        mapped_ptr = static_cast<u8*>(glMapBufferRange(
            gl_target, 0, buffer_size, flags | (coherent ? 0 : GL_MAP_FLUSH_EXPLICIT_BIT)));
#ifdef __OHOS__
    } else if (GLAD_GL_EXT_buffer_storage && glBufferStorageEXT != nullptr) {
        for (int drain_iter = 0; drain_iter < 32 && glGetError() != GL_NO_ERROR; ++drain_iter) {
        }
        // Prefer coherent persistent mapping on unified-memory mobile SoCs to eliminate per-draw
        // glFlushMappedBufferRange calls; gracefully fall back if rejected by the driver.
        const auto try_ext_storage = [&](bool use_coherent) -> bool {
            const GLbitfield storage_flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT_EXT |
                                             (use_coherent ? GL_MAP_COHERENT_BIT_EXT : 0);
            const GLbitfield map_flags = storage_flags | GL_MAP_UNSYNCHRONIZED_BIT |
                                         (use_coherent ? 0 : GL_MAP_FLUSH_EXPLICIT_BIT);
            glBufferStorageEXT(gl_target, allocate_size, nullptr, storage_flags);
            if (glGetError() != GL_NO_ERROR) {
                return false;
            }
            u8* ptr = static_cast<u8*>(glMapBufferRange(gl_target, 0, buffer_size, map_flags));
            if (ptr == nullptr || glGetError() != GL_NO_ERROR) {
                if (ptr != nullptr) {
                    glUnmapBuffer(gl_target);
                }
                return false;
            }
            mapped_ptr = ptr;
            mapped_offset = 0;
            persistent = true;
            coherent = use_coherent;
            return true;
        };

        if (!try_ext_storage(true)) {
            gl_buffer.Release();
            gl_buffer.Create();
            glBindBuffer(gl_target, gl_buffer.handle);
            if (!try_ext_storage(prefer_coherent)) {
                gl_buffer.Release();
                gl_buffer.Create();
                glBindBuffer(gl_target, gl_buffer.handle);
                persistent = false;
                coherent = false;
                mapped_ptr = nullptr;
                glBufferData(gl_target, allocate_size, nullptr, GL_STREAM_DRAW);
            }
        }

        if (persistent) {
            RegisterOhosRingState(this, buffer_size);
        }
#endif
    } else {
        glBufferData(gl_target, allocate_size, nullptr, GL_STREAM_DRAW);
    }

#ifdef __OHOS__
    if (!g_ohos_logged_storage_mode.exchange(true, std::memory_order_relaxed)) {
        LOG_INFO(Render_OpenGL,
                 "OGLStreamBuffer GL_EXT_buffer_storage persistent mapping: {} (coherent={})",
                 persistent ? "enabled" : "disabled (bounded glMapBufferRange fallback)", coherent);
    }
#endif
}

OGLStreamBuffer::~OGLStreamBuffer() {
#ifdef __OHOS__
    UnregisterOhosRingState(this);
#endif
    if (persistent) {
        glBindBuffer(gl_target, gl_buffer.handle);
        glUnmapBuffer(gl_target);
    }
    gl_buffer.Release();
}

GLuint OGLStreamBuffer::GetHandle() const {
    return gl_buffer.handle;
}

GLsizeiptr OGLStreamBuffer::GetSize() const {
    return buffer_size;
}

std::tuple<u8*, GLintptr, bool> OGLStreamBuffer::Map(GLsizeiptr size, GLintptr alignment) {
    ASSERT_MSG(size <= buffer_size, "Requested size {} exceeds buffer size {}", size, buffer_size);
    ASSERT(alignment <= buffer_size);
    mapped_size = size;

    if (alignment > 0) {
        buffer_pos = Common::AlignUp<std::size_t>(buffer_pos, alignment);
    }

    bool invalidate = false;
#ifdef __OHOS__
    if (persistent) {
        auto* ring = FindOhosRingState(this);
        if (buffer_pos + size > buffer_size) {
            if (ring != nullptr) {
                ring->FenceMask(ring->dirty_mask);
            }
            buffer_pos = 0;
            invalidate = true;
        }
        if (ring != nullptr && size > 0) {
            const uint32_t needed = ring->RangeMask(buffer_pos, size);
            ring->FenceMask(ring->dirty_mask & ~needed);
            ring->WaitMask(needed);
            ring->dirty_mask |= needed;
        }
        return std::make_tuple(mapped_ptr + buffer_pos - mapped_offset, buffer_pos, invalidate);
    }

    if (buffer_pos + size > buffer_size) {
        buffer_pos = 0;
        invalidate = true;
    }
    ASSERT(buffer_pos + size <= buffer_size);

    {
        MICROPROFILE_SCOPE(OpenGL_StreamBuffer);
        if (size > 0) {
            GLbitfield flags =
                GL_MAP_WRITE_BIT | (coherent ? GL_MAP_COHERENT_BIT : GL_MAP_FLUSH_EXPLICIT_BIT) |
                (invalidate ? GL_MAP_INVALIDATE_BUFFER_BIT : GL_MAP_UNSYNCHRONIZED_BIT);
            mapped_ptr = static_cast<u8*>(glMapBufferRange(gl_target, buffer_pos, size, flags));
        } else {
            mapped_ptr = nullptr;
        }
        mapped_offset = buffer_pos;
    }

    return std::make_tuple(mapped_ptr, buffer_pos, invalidate);
#else
    if (buffer_pos + size > buffer_size) {
        buffer_pos = 0;
        invalidate = true;

        if (persistent) {
            glUnmapBuffer(gl_target);
        }
    }

    if (invalidate || !persistent) {
        MICROPROFILE_SCOPE(OpenGL_StreamBuffer);
        GLbitfield flags = GL_MAP_WRITE_BIT | (persistent ? GL_MAP_PERSISTENT_BIT : 0) |
                           (coherent ? GL_MAP_COHERENT_BIT : GL_MAP_FLUSH_EXPLICIT_BIT) |
                           (invalidate ? GL_MAP_INVALIDATE_BUFFER_BIT : GL_MAP_UNSYNCHRONIZED_BIT);
        mapped_ptr = static_cast<u8*>(
            glMapBufferRange(gl_target, buffer_pos, buffer_size - buffer_pos, flags));
        mapped_offset = buffer_pos;
    }

    return std::make_tuple(mapped_ptr + buffer_pos - mapped_offset, buffer_pos, invalidate);
#endif
}

void OGLStreamBuffer::Unmap(GLsizeiptr size) {
    ASSERT(size <= mapped_size);

    if (!coherent && size > 0) {
        glFlushMappedBufferRange(gl_target, buffer_pos - mapped_offset, size);
    }

#ifdef __OHOS__
    if (!persistent && mapped_size > 0) {
        glUnmapBuffer(gl_target);
    }
#else
    if (!persistent) {
        glUnmapBuffer(gl_target);
    }
#endif

    buffer_pos += size;
}

} // namespace OpenGL
