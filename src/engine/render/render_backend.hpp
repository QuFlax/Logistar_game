#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include "engine/math/int_point.hpp"
#include "image.hpp"
#include "render_geometry.hpp"
#include "shader_program.hpp"
#include "texture_2d.hpp"

enum class RenderTarget : uint8_t { screen, lightmap };

class RenderBackend {
public:
    virtual ~RenderBackend() = default;
    virtual const char* getName() const = 0;
    //
    virtual void resize(const IntPoint size) = 0;
    virtual void beginFrame() = 0;
    virtual void endFrame() = 0;
    //
    virtual void setRenderTarget(const RenderTarget target) = 0;
    virtual void setProgram(const uintptr_t program, const Pipeline& pipeline) = 0;
    virtual void setTexture(const uintptr_t texture) = 0;
    // clip = position * view.xy + view.zw  (scale x, scale y, offset x, offset y)
    virtual void setView(const float (&view)[4]) = 0;
    virtual void setScissor(const bool enabled, const IntPoint pos, const IntPoint size) = 0;
    virtual void drawSprites(const Vertex* vertices, const size_t spriteCount) = 0;
    //
    virtual Image readPixels() = 0;
    //
    virtual uintptr_t createTexture(const Image& image, const ScaleMode minFilter,
        const ScaleMode magFilter, const WrapMode wrapMode, const float maxAnisotropy) = 0;
    virtual void destroyTexture(const uintptr_t texture) = 0;
    virtual uintptr_t createProgram(const std::filesystem::path& vertexPath,
        const std::filesystem::path& fragmentPath, const Pipeline& pipeline) = 0;
    virtual void destroyProgram(const uintptr_t program) = 0;
};

namespace render {
    RenderBackend& backend();
    void setBackend(RenderBackend* backend) noexcept;
}
