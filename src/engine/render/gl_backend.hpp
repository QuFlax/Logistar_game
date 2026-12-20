#pragma once
#include "render_backend.hpp"

class GLBackend final : public RenderBackend {
    unsigned int uboView = 0;
    unsigned int vao = 0, vbo = 0, ebo = 0;
    unsigned int lightmapFBO = 0, lightmapTexture = 0;
    IntPoint viewportSize;
    IntPoint lightmapSize;
public:
    explicit GLBackend(const IntPoint size);
    ~GLBackend() final;
    //
    const char* getName() const final { return "OpenGL 4.6"; }
    void resize(const IntPoint size) final;
    void beginFrame() final;
    void endFrame() final {}
    void setRenderTarget(const RenderTarget target) final;
    void setProgram(const uintptr_t program, const Pipeline& pipeline) final;
    void setTexture(const uintptr_t texture) final;
    void setView(const float (&view)[4]) final;
    void setScissor(const bool enabled, const IntPoint pos, const IntPoint size) final;
    void drawSprites(const Vertex* vertices, const size_t spriteCount) final;
    Image readPixels() final;
    uintptr_t createTexture(const Image& image, const ScaleMode minFilter,
        const ScaleMode magFilter, const WrapMode wrapMode, const float maxAnisotropy) final;
    void destroyTexture(const uintptr_t texture) final;
    uintptr_t createProgram(const std::filesystem::path& vertexPath,
        const std::filesystem::path& fragmentPath, const Pipeline& pipeline) final;
    void destroyProgram(const uintptr_t program) final;
private:
    void createLightmap(const IntPoint size);
    void destroyLightmap();
    t1_disable_copy_and_move(GLBackend)
};
