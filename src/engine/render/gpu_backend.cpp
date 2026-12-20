#include "gpu_backend.hpp"
//
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include "engine/debug/logger.hpp"
#include "engine/math/math.hpp"

static debug::Logger logger("sdl_gpu");

static constexpr SDL_GPUTextureFormat TARGET_FORMAT = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;

[[noreturn]] static void fail(const char* what) {
    throw std::runtime_error(std::string("SDL_GPU: ") + what + ": " + SDL_GetError());
}

// CPU-visible staging buffer: the only way to get data into GPU buffers and textures.
static SDL_GPUTransferBuffer* createTransfer(SDL_GPUDevice* device, const SDL_GPUTransferBufferUsage usage, const Uint32 bytes) {
    SDL_GPUTransferBufferCreateInfo info = {};
    info.usage = usage;
    info.size = bytes;
    SDL_GPUTransferBuffer* transfer = SDL_CreateGPUTransferBuffer(device, &info);
    if (!transfer) fail("transfer buffer");
    return transfer;
}

// cycle = true lets SDL hand out fresh memory if the GPU still reads the previous contents.
static void writeTransfer(SDL_GPUDevice* device, SDL_GPUTransferBuffer* transfer,
    const void* data, const Uint32 bytes, const bool cycle = false)
{
    void* mapped = SDL_MapGPUTransferBuffer(device, transfer, cycle);
    if (!mapped) fail("map transfer buffer");
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(device, transfer);
}

// clear = false keeps what is already in the texture.
static SDL_GPURenderPass* beginPass(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* texture, const bool clear) {
    SDL_GPUColorTargetInfo color = {};
    color.texture = texture;
    color.clear_color = { 0.f, 0.f, 0.f, 1.f };
    color.load_op = clear ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
    color.store_op = SDL_GPU_STOREOP_STORE;
    return SDL_BeginGPURenderPass(cmd, &color, 1, nullptr);
}

GPUBackend::GPUBackend(SDL_GPUDevice* device, SDL_Window* window, const IntPoint size) :
    device(device), window(window), size(size), shaderFormats(SDL_GetGPUShaderFormats(device)) {
    static_assert(RenderGeometry::MAX_VERTICES <= 0x10000);
    std::vector<uint16_t> indices;
    indices.reserve(RenderGeometry::MAX_INDICES);
    for (uint16_t i = 0; i < RenderGeometry::MAX_SPRITES; ++i) {
        const uint16_t o = i * 4;
        indices.insert(indices.end(), { uint16_t(o + 0), uint16_t(o + 1), uint16_t(o + 2),
                                        uint16_t(o + 3), uint16_t(o + 0), uint16_t(o + 2) });
    }
    const Uint32 indexBytes = Uint32(indices.size() * sizeof(uint16_t));

    SDL_GPUBufferCreateInfo bufferInfo = {};
    bufferInfo.usage = SDL_GPU_BUFFERUSAGE_INDEX;
    bufferInfo.size = indexBytes;
    indexBuffer = SDL_CreateGPUBuffer(device, &bufferInfo);
    if (!indexBuffer) fail("index buffer");

    SDL_GPUTransferBuffer* transfer = createTransfer(device, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, indexBytes);
    writeTransfer(device, transfer, indices.data(), indexBytes);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTransferBufferLocation src = { transfer, 0 };
    SDL_GPUBufferRegion dst = { indexBuffer, 0, indexBytes };
    SDL_UploadToGPUBuffer(copy, &src, &dst, false);
    SDL_EndGPUCopyPass(copy);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transfer);

    SDL_GPUSamplerCreateInfo samplerInfo = {};
    samplerInfo.min_filter = SDL_GPU_FILTER_LINEAR;
    samplerInfo.mag_filter = SDL_GPU_FILTER_LINEAR;
    samplerInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    samplerInfo.address_mode_u = samplerInfo.address_mode_v = samplerInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    lightmapSampler = SDL_CreateGPUSampler(device, &samplerInfo);
    if (!lightmapSampler) fail("lightmap sampler");

    createTargets(size);

    // Fixed size, enough for one full batch; a frame that needs more is split in flushChunk.
    vertexCapacity = std::bit_ceil(Uint32(RenderGeometry::MAX_VERTICES * sizeof(Vertex)));
    SDL_GPUBufferCreateInfo vertexInfo = {};
    vertexInfo.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vertexInfo.size = vertexCapacity;
    vertexBuffer = SDL_CreateGPUBuffer(device, &vertexInfo);
    if (!vertexBuffer) fail("vertex buffer");
    vertexTransfer = createTransfer(device, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, vertexCapacity);
    logger.info("SDL_GPU device created, driver: {}", SDL_GetGPUDeviceDriver(device));
}

GPUBackend::~GPUBackend() {
    if (frameCmd) {
        endPass();
        SDL_CancelGPUCommandBuffer(frameCmd);
    }
    if (mappedVertices) SDL_UnmapGPUTransferBuffer(device, vertexTransfer);
    SDL_WaitForGPUIdle(device);
    destroyTargets();
    if (lightmapSampler)  SDL_ReleaseGPUSampler(device, lightmapSampler);
    if (indexBuffer)      SDL_ReleaseGPUBuffer(device, indexBuffer);
    if (vertexBuffer)     SDL_ReleaseGPUBuffer(device, vertexBuffer);
    if (vertexTransfer)   SDL_ReleaseGPUTransferBuffer(device, vertexTransfer);
    SDL_ReleaseWindowFromGPUDevice(device, window);
}

void GPUBackend::createTargets(const IntPoint newSize) {
    size = IntPoint(std::max(newSize.x, 1), std::max(newSize.y, 1));
    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = TARGET_FORMAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = Uint32(size.x);
    info.height = Uint32(size.y);
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    sceneTexture = SDL_CreateGPUTexture(device, &info);
    lightmapTexture = SDL_CreateGPUTexture(device, &info);
    if (!sceneTexture || !lightmapTexture) fail("render targets");
    clearTexture(sceneTexture);
    clearTexture(lightmapTexture);
}

void GPUBackend::destroyTargets() {
    if (sceneTexture)    SDL_ReleaseGPUTexture(device, sceneTexture);
    if (lightmapTexture) SDL_ReleaseGPUTexture(device, lightmapTexture);
    sceneTexture = lightmapTexture = nullptr;
}

void GPUBackend::clearTexture(SDL_GPUTexture* clearedTexture) {
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_EndGPURenderPass(beginPass(cmd, clearedTexture, true));
    SDL_SubmitGPUCommandBuffer(cmd);
}

void GPUBackend::resize(const IntPoint newSize) {
    if (newSize.x <= 0 || newSize.y <= 0 || newSize == size)
        return;
    destroyTargets();
    createTargets(newSize);
}

// Frame recording, no command list:
//   frameCmd   - render passes, recorded right away in drawSprites
//   upload cmd - one copy pass with the frame's vertices, created in endFrame
// The upload is SUBMITTED before frameCmd, so the GPU runs it first even though
// the draws were recorded earlier. vertexBuffer is therefore uploaded without
// cycling: the draws already bound it, cycling would swap it under them.

void GPUBackend::beginFrame() {
    if (frameCmd)
        return; // frame already open
    target = RenderTarget::screen;
    frameCmd = SDL_AcquireGPUCommandBuffer(device);
    if (!frameCmd) {
        logger.error("Failed to acquire command buffer: {}", SDL_GetError());
        return;
    }
    sceneCleared = false;
    mapVertices();
}

void GPUBackend::setView(const float (&newView)[4]) {
    std::memcpy(view, newView, sizeof(view));
}

void GPUBackend::setScissor(const bool enabled, const IntPoint pos, const IntPoint scissorSize) {
    scissorOn = enabled;
    scissor = SDL_Rect{ pos.x, pos.y, scissorSize.x, scissorSize.y };
}

// cycle = true: the previous upload may still be reading this transfer buffer,
// SDL hands out fresh memory instead of waiting.
void GPUBackend::mapVertices() {
    vertexCount = 0;
    mappedVertices = static_cast<Vertex*>(SDL_MapGPUTransferBuffer(device, vertexTransfer, true));
    if (!mappedVertices) fail("map vertex transfer buffer");
}

// Unmaps the transfer buffer and submits a copy pass that moves this chunk's vertices into vertexBuffer.
void GPUBackend::submitVertices() {
    if (!mappedVertices)
        return;
    SDL_UnmapGPUTransferBuffer(device, vertexTransfer);
    mappedVertices = nullptr;
    if (vertexCount == 0)
        return;
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    if (!cmd) {
        logger.error("Failed to acquire upload command buffer: {}", SDL_GetError());
        return;
    }
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTransferBufferLocation src = { vertexTransfer, 0 };
    SDL_GPUBufferRegion dst = { vertexBuffer, 0, Uint32(vertexCount * sizeof(Vertex)) };
    SDL_UploadToGPUBuffer(copy, &src, &dst, false);
    SDL_EndGPUCopyPass(copy);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void GPUBackend::endPass() {
    if (pass)
        SDL_EndGPURenderPass(pass);
    pass = nullptr;
}

// Opens a render pass on the current target if the open one targets something else.
// The scene is cleared by its first pass of the frame, later passes draw on top.
// The lightmap is cleared by every pass, so light must be drawn in one run.
void GPUBackend::ensurePass() {
    if (pass && passTarget == target)
        return;
    endPass();
    const bool isScreen = target == RenderTarget::screen;
    pass = beginPass(frameCmd, isScreen ? sceneTexture : lightmapTexture, !(isScreen && sceneCleared));
    passTarget = target;
    sceneCleared = sceneCleared || isScreen;
    boundPipeline = nullptr;

    SDL_GPUBufferBinding vertexBinding = { vertexBuffer, 0 };
    SDL_BindGPUVertexBuffers(pass, 0, &vertexBinding, 1);
    SDL_GPUBufferBinding indexBinding = { indexBuffer, 0 };
    SDL_BindGPUIndexBuffer(pass, &indexBinding, SDL_GPU_INDEXELEMENTSIZE_16BIT);
}

// The frame has more vertices than vertexBuffer holds: send what we have and continue in a new command buffer.
void GPUBackend::flushChunk() {
    endPass();
    submitVertices();
    SDL_SubmitGPUCommandBuffer(frameCmd);
    frameCmd = SDL_AcquireGPUCommandBuffer(device);
    if (!frameCmd) fail("command buffer");
    mapVertices();
}

void GPUBackend::drawSprites(const Vertex* vertices, const size_t spriteCount) {
    if (!frameCmd || !currentPipeline || !texture || spriteCount == 0)
        return;
    const SDL_Rect full = { 0, 0, size.x, size.y };
    SDL_Rect rect = full;
    if (scissorOn && !SDL_GetRectIntersection(&scissor, &full, &rect))
        return; // scissor is entirely off-screen

    const uint32_t count = uint32_t(spriteCount * 4);
    if (count * sizeof(Vertex) > vertexCapacity) {
        logger.error("drawSprites: {} sprites don't fit in the vertex buffer", spriteCount);
        return;
    }
    if ((vertexCount + count) * sizeof(Vertex) > vertexCapacity)
        flushChunk();
    std::memcpy(mappedVertices + vertexCount, vertices, count * sizeof(Vertex));

    ensurePass();
    if (currentPipeline != boundPipeline) {
        boundPipeline = currentPipeline;
        SDL_BindGPUGraphicsPipeline(pass, boundPipeline);
    }
    SDL_SetGPUScissor(pass, &rect);
    // Light sources don't read textures; the scene reads its texture + the lightmap.
    if (target == RenderTarget::screen) {
        const SDL_GPUTextureSamplerBinding samplers[2] = {
            { texture->texture, texture->sampler }, { lightmapTexture, lightmapSampler } };
        SDL_BindGPUFragmentSamplers(pass, 0, samplers, 2);
    }
    SDL_PushGPUVertexUniformData(frameCmd, 0, view, sizeof(view));
    // 4 vertices / 6 indices per sprite; the shared index buffer always starts at 0,
    // vertexCount shifts it onto this draw's vertices.
    SDL_DrawGPUIndexedPrimitives(pass, uint32_t(spriteCount * 6), 1, 0, Sint32(vertexCount), 0);
    vertexCount += count;
}

void GPUBackend::endFrame() {
    if (!frameCmd)
        return;
    endPass();
    if (!sceneCleared) // nothing was drawn to the scene this frame
        SDL_EndGPURenderPass(beginPass(frameCmd, sceneTexture, true));
    submitVertices(); // before frameCmd: its draws read these vertices

    SDL_GPUCommandBuffer* cmd = frameCmd;
    frameCmd = nullptr;
    SDL_GPUTexture* swapchain = nullptr;
    Uint32 swapchainW = 0, swapchainH = 0;
    if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window, &swapchain, &swapchainW, &swapchainH))
        logger.error("Failed to acquire swapchain texture: {}", SDL_GetError());
    if (swapchain) { // null when the window is minimized
        SDL_GPUBlitInfo blit = {};
        blit.source.texture = sceneTexture;
        blit.source.w = Uint32(size.x);
        blit.source.h = Uint32(size.y);
        blit.destination.texture = swapchain;
        blit.destination.w = swapchainW;
        blit.destination.h = swapchainH;
        blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
        blit.filter = SDL_GPU_FILTER_LINEAR;
        SDL_BlitGPUTexture(cmd, &blit);
    }
    if (!SDL_SubmitGPUCommandBuffer(cmd))
        logger.error("Failed to submit command buffer: {}", SDL_GetError());
}

Image GPUBackend::readPixels() {
    constexpr int CHANNELS = 4;
    const Uint32 bytes = Uint32(size.x) * Uint32(size.y) * CHANNELS;
    SDL_WaitForGPUIdle(device);

    SDL_GPUTransferBuffer* transfer = createTransfer(device, SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, bytes);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureRegion src = {};
    src.texture = sceneTexture;
    src.w = Uint32(size.x);
    src.h = Uint32(size.y);
    src.d = 1;
    SDL_GPUTextureTransferInfo dst = {};
    dst.transfer_buffer = transfer;
    dst.pixels_per_row = Uint32(size.x);
    dst.rows_per_layer = Uint32(size.y);
    SDL_DownloadFromGPUTexture(copy, &src, &dst);
    SDL_EndGPUCopyPass(copy);
    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    SDL_WaitForGPUFences(device, true, &fence, 1);
    SDL_ReleaseGPUFence(device, fence);

    std::vector<uint8_t> data(bytes);
    if (const void* mapped = SDL_MapGPUTransferBuffer(device, transfer, false)) {
        std::memcpy(data.data(), mapped, bytes);
        SDL_UnmapGPUTransferBuffer(device, transfer);
    }
    SDL_ReleaseGPUTransferBuffer(device, transfer);
    return Image(size.x, size.y, CHANNELS, std::move(data));
}

static constexpr SDL_GPUFilter toFilter(const ScaleMode mode) noexcept {
    switch (mode) {
    case ScaleMode::nearest:
    case ScaleMode::nearest_hard_mip:
    case ScaleMode::nearest_smooth_mip: return SDL_GPU_FILTER_NEAREST;
    default:                            return SDL_GPU_FILTER_LINEAR;
    }
}

static constexpr SDL_GPUSamplerMipmapMode toMipMode(const ScaleMode mode) noexcept {
    switch (mode) {
    case ScaleMode::nearest_smooth_mip:
    case ScaleMode::linear_smooth_mip:
    case ScaleMode::anisotropic: return SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    default:                     return SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    }
}

static constexpr bool usesMipmaps(const ScaleMode mode) noexcept {
    return mode != ScaleMode::nearest && mode != ScaleMode::linear;
}

static constexpr SDL_GPUSamplerAddressMode toAddressMode(const WrapMode mode) noexcept {
    switch (mode) {
    case WrapMode::repeat:          return SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    case WrapMode::mirrored_repeat: return SDL_GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT;
    default:                        return SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    }
}

static constexpr uint32_t calcMipLevels(const int width, const int height) noexcept {
    const unsigned int maxDim = static_cast<unsigned int>(mh::max(width, height));
    return maxDim > 0 ? static_cast<uint32_t>(std::bit_width(maxDim)) : 1;
}

SDL_GPUSampler* GPUBackend::createSampler(const ScaleMode minFilter, const ScaleMode magFilter,
    const WrapMode wrapMode, const float maxAnisotropy)
{
    const bool anisotropic = (minFilter == ScaleMode::anisotropic || magFilter == ScaleMode::anisotropic)
        && maxAnisotropy > 1.f;
    const float aniso = anisotropic ? std::min(maxAnisotropy, 16.f) : 1.f;

    SDL_GPUSamplerCreateInfo info = {};
    info.min_filter = toFilter(minFilter);
    info.mag_filter = toFilter(magFilter);
    info.mipmap_mode = toMipMode(minFilter);
    info.address_mode_u = info.address_mode_v = info.address_mode_w = toAddressMode(wrapMode);
    info.min_lod = 0.f;
    info.max_lod = usesMipmaps(minFilter) ? 1000.f : 0.f;
    info.enable_anisotropy = anisotropic;
    info.max_anisotropy = aniso;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &info);
    if (!sampler) fail("sampler");
    return sampler;
}

uintptr_t GPUBackend::createTexture(const Image& image, const ScaleMode minFilter,
    const ScaleMode magFilter, const WrapMode wrapMode, const float maxAnisotropy)
{
    SDL_GPUTextureFormat format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    int channels = 4;
    switch (image.channels) {
    case 1: format = SDL_GPU_TEXTUREFORMAT_R8_UNORM;   channels = 1; break;
    case 2: format = SDL_GPU_TEXTUREFORMAT_R8G8_UNORM; channels = 2; break;
    default: break;
    }
    const size_t pixelCount = size_t(image.width) * size_t(image.height);
    std::vector<uint8_t> expanded;
    const uint8_t* pixels = image.data.data();
    if (image.channels == 3) {
        expanded.resize(pixelCount * 4);
        for (size_t p = 0; p < pixelCount; ++p) {
            expanded[p * 4 + 0] = image.data[p * 3 + 0];
            expanded[p * 4 + 1] = image.data[p * 3 + 1];
            expanded[p * 4 + 2] = image.data[p * 3 + 2];
            expanded[p * 4 + 3] = 0xFF;
        }
        pixels = expanded.data();
    }
    const Uint32 bytes = Uint32(pixelCount * channels);
    const bool hasMipmaps = usesMipmaps(minFilter);

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = format;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | (hasMipmaps ? SDL_GPU_TEXTUREUSAGE_COLOR_TARGET : 0);
    info.width = Uint32(image.width);
    info.height = Uint32(image.height);
    info.layer_count_or_depth = 1;
    info.num_levels = hasMipmaps ? calcMipLevels(image.width, image.height) : 1;
    SDL_GPUTexture* gpuTexture = SDL_CreateGPUTexture(device, &info);
    if (!gpuTexture) fail("texture");

    SDL_GPUTransferBuffer* transfer = createTransfer(device, SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, bytes);
    writeTransfer(device, transfer, pixels, bytes);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureTransferInfo src = {};
    src.transfer_buffer = transfer;
    src.pixels_per_row = Uint32(image.width);
    src.rows_per_layer = Uint32(image.height);
    SDL_GPUTextureRegion dst = {};
    dst.texture = gpuTexture;
    dst.w = Uint32(image.width);
    dst.h = Uint32(image.height);
    dst.d = 1;
    SDL_UploadToGPUTexture(copy, &src, &dst, false);
    SDL_EndGPUCopyPass(copy);
    if (hasMipmaps)
        SDL_GenerateMipmapsForGPUTexture(cmd, gpuTexture);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transfer);

    Texture* result = new Texture{ gpuTexture, createSampler(minFilter, magFilter, wrapMode, maxAnisotropy) };
    return reinterpret_cast<uintptr_t>(result);
}

void GPUBackend::destroyTexture(const uintptr_t handle) {
    Texture* result = reinterpret_cast<Texture*>(handle);
    SDL_ReleaseGPUTexture(device, result->texture);
    SDL_ReleaseGPUSampler(device, result->sampler);
    delete result;
}

SDL_GPUShader* GPUBackend::loadShader(const std::filesystem::path& glslPath,
    const SDL_GPUShaderStage stage, const uint32_t samplers)
{
    SDL_GPUShaderFormat format;
    const char* folder;
    const char* extension;
    if (shaderFormats & SDL_GPU_SHADERFORMAT_SPIRV) {
        format = SDL_GPU_SHADERFORMAT_SPIRV; folder = "spirv"; extension = ".spv";
    }
    else if (shaderFormats & SDL_GPU_SHADERFORMAT_DXIL) {
        format = SDL_GPU_SHADERFORMAT_DXIL; folder = "dxil"; extension = ".dxil";
    }
    else {
        throw std::runtime_error("SDL_GPU: device supports neither SPIR-V nor DXIL shaders.");
    }
    const std::filesystem::path path = glslPath.parent_path().parent_path() / folder / (glslPath.stem().string() + extension);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("SDL_GPU: shader not found: '" + path.string() + "'. Run scripts/compile_shaders.ps1.");
    std::vector<uint8_t> code(size_t(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), std::streamsize(code.size()));

    SDL_GPUShaderCreateInfo info = {};
    info.code = code.data();
    info.code_size = code.size();
    info.entrypoint = "main";
    info.format = format;
    info.stage = stage;
    info.num_samplers = samplers;
    info.num_uniform_buffers = stage == SDL_GPU_SHADERSTAGE_VERTEX ? 1 : 0;
    SDL_GPUShader* shader = SDL_CreateGPUShader(device, &info);
    if (!shader)
        throw std::runtime_error("SDL_GPU: failed to create shader '" + path.string() + "': " + SDL_GetError());
    return shader;
}

static constexpr SDL_GPUBlendFactor toBlend(const Blend blend) noexcept {
    switch (blend.v) {
    case 0x0000: return SDL_GPU_BLENDFACTOR_ZERO;
    case 0x0001: return SDL_GPU_BLENDFACTOR_ONE;
    case 0x0301: return SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0302: return SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    case 0x0303: return SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    }
    return SDL_GPU_BLENDFACTOR_ONE;
}

uintptr_t GPUBackend::createProgram(const std::filesystem::path& vertexPath,
    const std::filesystem::path& fragmentPath, const Pipeline& pipeline)
{
    SDL_GPUShader* vertexShader = loadShader(vertexPath, SDL_GPU_SHADERSTAGE_VERTEX, 0);
    SDL_GPUShader* fragmentShader = nullptr;
    try {
        fragmentShader = loadShader(fragmentPath, SDL_GPU_SHADERSTAGE_FRAGMENT, 2);
    }
    catch (...) {
        SDL_ReleaseGPUShader(device, vertexShader);
        throw;
    }

    SDL_GPUVertexBufferDescription bufferDescription = {};
    bufferDescription.slot = 0;
    bufferDescription.pitch = sizeof(Vertex);
    bufferDescription.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute attributes[4] = {};
    attributes[0] = { 0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2,     Uint32(offsetof(Vertex, x)) };
    attributes[1] = { 1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2,     Uint32(offsetof(Vertex, u)) };
    attributes[2] = { 2, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, Uint32(offsetof(Vertex, color)) };
    attributes[3] = { 3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2,     Uint32(offsetof(Vertex, tx)) };

    SDL_GPUColorTargetDescription colorTarget = {};
    colorTarget.format = TARGET_FORMAT;
    colorTarget.blend_state.enable_blend = true;
    colorTarget.blend_state.src_color_blendfactor = toBlend(pipeline.srcBlend);
    colorTarget.blend_state.dst_color_blendfactor = toBlend(pipeline.dstBlend);
    colorTarget.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    colorTarget.blend_state.src_alpha_blendfactor = toBlend(pipeline.srcBlend);
    colorTarget.blend_state.dst_alpha_blendfactor = toBlend(pipeline.dstBlend);
    colorTarget.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUGraphicsPipelineCreateInfo info = {};
    info.vertex_shader = vertexShader;
    info.fragment_shader = fragmentShader;
    info.vertex_input_state.vertex_buffer_descriptions = &bufferDescription;
    info.vertex_input_state.num_vertex_buffers = 1;
    info.vertex_input_state.vertex_attributes = attributes;
    info.vertex_input_state.num_vertex_attributes = 4;
    info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    info.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    info.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    info.rasterizer_state.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    info.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
    info.target_info.color_target_descriptions = &colorTarget;
    info.target_info.num_color_targets = 1;

    SDL_GPUGraphicsPipeline* gpuPipeline = SDL_CreateGPUGraphicsPipeline(device, &info);
    SDL_ReleaseGPUShader(device, vertexShader);
    SDL_ReleaseGPUShader(device, fragmentShader);
    if (!gpuPipeline) fail("graphics pipeline");
    return reinterpret_cast<uintptr_t>(gpuPipeline);
}

void GPUBackend::destroyProgram(const uintptr_t handle) {
    SDL_ReleaseGPUGraphicsPipeline(device, reinterpret_cast<SDL_GPUGraphicsPipeline*>(handle));
}
