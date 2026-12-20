#pragma once
#include <SDL3/SDL.h>
#include "render_backend.hpp"

//
//
class GPUBackend final : public RenderBackend {
    struct Texture {
        SDL_GPUTexture* texture = nullptr;
        SDL_GPUSampler* sampler = nullptr;
    };
    SDL_GPUDevice* device;
    SDL_Window* window;
    IntPoint size;
    SDL_GPUShaderFormat shaderFormats;
    //
    SDL_GPUTexture* sceneTexture = nullptr;
    SDL_GPUTexture* lightmapTexture = nullptr;
    SDL_GPUSampler* lightmapSampler = nullptr;
    SDL_GPUBuffer* indexBuffer = nullptr;
    SDL_GPUBuffer* vertexBuffer = nullptr;
    SDL_GPUTransferBuffer* vertexTransfer = nullptr;
    uint32_t vertexCapacity = 0; // bytes, same for vertexBuffer and vertexTransfer
    // current frame
    SDL_GPUCommandBuffer* frameCmd = nullptr;   // between beginFrame and endFrame
    SDL_GPURenderPass* pass = nullptr;          // open pass in frameCmd
    RenderTarget passTarget = RenderTarget::screen;
    SDL_GPUGraphicsPipeline* boundPipeline = nullptr;
    bool sceneCleared = false;
    Vertex* mappedVertices = nullptr;           // vertexTransfer while it is mapped
    uint32_t vertexCount = 0;                   // vertices written since the last upload
    // state set by Renderer, used by the next drawSprites
    RenderTarget target = RenderTarget::screen;
    SDL_GPUGraphicsPipeline* currentPipeline = nullptr;
    const Texture* texture = nullptr;
    float view[4] = { 1.f, 1.f, 0.f, 0.f };
    SDL_Rect scissor = {};
    bool scissorOn = false;
public:
    GPUBackend(SDL_GPUDevice* device, SDL_Window* window, const IntPoint size);
    ~GPUBackend() final;
    //
    const char* getName() const final { return SDL_GetGPUDeviceDriver(device); }
    void resize(const IntPoint size) final;
    void beginFrame() final;
    void endFrame() final;
    void setRenderTarget(const RenderTarget newTarget) final { target = newTarget; }
    void setProgram(const uintptr_t newProgram, const Pipeline&) final { currentPipeline = reinterpret_cast<SDL_GPUGraphicsPipeline*>(newProgram); }
    void setTexture(const uintptr_t newTexture) final { texture = reinterpret_cast<const Texture*>(newTexture); }
    void setView(const float (&newView)[4]) final;
    void setScissor(const bool enabled, const IntPoint pos, const IntPoint scissorSize) final;
    void drawSprites(const Vertex* vertices, const size_t spriteCount) final;
    Image readPixels() final;
    uintptr_t createTexture(const Image& image, const ScaleMode minFilter,
        const ScaleMode magFilter, const WrapMode wrapMode, const float maxAnisotropy) final;
    void destroyTexture(const uintptr_t handle) final;
    uintptr_t createProgram(const std::filesystem::path& vertexPath,
        const std::filesystem::path& fragmentPath, const Pipeline& pipeline) final;
    void destroyProgram(const uintptr_t handle) final;
private:
    void createTargets(const IntPoint newSize);
    void destroyTargets();
    void clearTexture(SDL_GPUTexture* clearedTexture);
    void mapVertices();
    void submitVertices();
    void ensurePass();
    void endPass();
    void flushChunk();
    SDL_GPUSampler* createSampler(const ScaleMode minFilter, const ScaleMode magFilter,
        const WrapMode wrapMode, const float maxAnisotropy);
    SDL_GPUShader* loadShader(const std::filesystem::path& glslPath, const SDL_GPUShaderStage stage, const uint32_t samplers);
    t1_disable_copy_and_move(GPUBackend)
};
