#include "renderer.hpp"
//
#include "engine/debug/logger.hpp"
#include "engine/window/render_context.hpp"
#include "image.hpp"
#include "render_backend.hpp"
#include "render_geometry.hpp"
#include "shader_program.hpp"

static debug::Logger logger("renderer");

static RenderBackend* currentBackend = nullptr;

RenderBackend& render::backend() { return *currentBackend; }
void render::setBackend(RenderBackend* backend) noexcept { currentBackend = backend; }

Renderer::Renderer(RenderContext& context, const IntPoint size) : viewportSize(FloatPoint(size.x, size.y)) {
    backend = context.createBackend(size);
    render::setBackend(backend.get());
    batchGeometry = std::make_unique<RenderGeometry>();
    logger.info("Renderer created, backend: {}", backend->getName());
}

Renderer::~Renderer() {
    atlasTexture.reset();
    render::setBackend(nullptr);
}

const char* Renderer::getBackendName() const {
    return backend->getName();
}

void Renderer::flush() {
    if (batchGeometry->empty())
        return;
    backend->drawSprites(batchGeometry->data(), batchGeometry->spriteCount());
    batchGeometry->clear();
}

void Renderer::setScissor(const IntPoint pos, const IntPoint size) {
    flush();
    scissorEnabled = true;
    backend->setScissor(true, pos, size);
}

void Renderer::resetScissor() {
    flush();
    scissorEnabled = false;
    backend->setScissor(false, IntPoint(0, 0), IntPoint(0, 0));
}

void Renderer::setShaderProgram(const ShaderProgram& shaderProgram) {
    const Pipeline pipeline = shaderProgram.getPipeline();

    if (pipeline.useLightmap != targetLightmap) {
        flush();
        targetLightmap = pipeline.useLightmap;
        backend->setRenderTarget(targetLightmap ? RenderTarget::lightmap : RenderTarget::screen);
        currentTexture = 0;
    }

    if (shaderProgram.getHandle() != currentShaderProgram) {
        flush();
        currentShaderProgram = shaderProgram.getHandle();
    }
    backend->setProgram(currentShaderProgram, pipeline);
}

void Renderer::setView(const float scale, const FloatPoint translation) {
    flush();
    // Pixels -> clip space [-1, 1], y down. Shader: clip = pos * view.xy + view.zw
    const float sx = 2.0f * scale / viewportSize.x;
    const float sy = -2.0f * scale / viewportSize.y;
    const float view[4] = {
        sx, sy,
        -1.0f - translation.x * sx,
         1.0f - translation.y * sy,
    };
    backend->setView(view);
}

void Renderer::clear() {
    targetLightmap = false;
    backend->beginFrame();
}

void Renderer::present() {
    flush();
    backend->endFrame();
}

void Renderer::resize(const IntPoint size) {
    flush();
    viewportSize = FloatPoint(size.x, size.y);
    backend->resize(size);
}

static inline void prepareDraw(const Texture2D& texture2D, uintptr_t& currentTexture,
    RenderGeometry& batchGeometry, RenderBackend& backend, const bool full)
{
    if (texture2D.getHandle() != currentTexture || full) {
        if (!batchGeometry.empty()) {
            backend.drawSprites(batchGeometry.data(), batchGeometry.spriteCount());
            batchGeometry.clear();
        }
        currentTexture = texture2D.getHandle();
        backend.setTexture(currentTexture);
    }
}

void Renderer::draw(const Texture2D& texture2D, const TextureRect& textureRect,
    const FloatPoint position, const FloatPoint size,
    const FloatPoint origin, const float angleRad, const uint32_t color)
{
    prepareDraw(texture2D, currentTexture, *batchGeometry, *backend, batchGeometry->isFull());
    batchGeometry->addQuad(textureRect, position, size, origin, angleRad, color);
}

void Renderer::draw(const TextureRect& textureRect,
    const FloatPoint position, const FloatPoint size,
    const FloatPoint origin, const float angleRad, const uint32_t color)
{
    draw(*atlasTexture, textureRect, position, size, origin, angleRad, color);
}

void Renderer::drawRect(const FloatPoint position, const FloatPoint size,
    const FloatPoint origin, const float angleRad, const uint32_t color)
{
    draw(*atlasTexture, whiteRect, position, size, origin, angleRad, color);
}

void Renderer::drawIrregularQuad(const FloatPoint p0, const FloatPoint p1,
    const FloatPoint p2, const FloatPoint p3, const uint32_t color) {
    prepareDraw(*atlasTexture, currentTexture, *batchGeometry, *backend, batchGeometry->isFull());
    batchGeometry->addIrregularQuad(whiteRect, p0, p1, p2, p3, color);
}

void Renderer::createAtlasTexture(const Image& image) {
    if (image.valid())
        atlasTexture.emplace(image);
}

Image Renderer::takeScreenshot() const {
    return backend->readPixels();
}
