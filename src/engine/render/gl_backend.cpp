#include "gl_backend.hpp"
//
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <glad/glad.h>
#include "engine/debug/logger.hpp"
#include "engine/io/io.hpp"
#include "engine/math/math.hpp"

static debug::Logger logger("opengl");

GLBackend::GLBackend(const IntPoint size) : viewportSize(size) {
    if (!gladLoadGL())
        throw std::runtime_error("GLAD initialization failed");

    glCreateBuffers(1, &uboView);
    glNamedBufferData(uboView, sizeof(float[4]), nullptr, GL_DYNAMIC_DRAW);
    constexpr unsigned int VIEW_SLOT = 0;
    glBindBufferBase(GL_UNIFORM_BUFFER, VIEW_SLOT, uboView);

    constexpr GLuint VERTEX_SLOT_0 = 0;
    constexpr GLint COMPONENTS_VEC2 = 2;
    enum Loc : GLuint { position = 0, texcoord = 1, color = 2, local_tex = 3 };

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);

    glNamedBufferStorage(vbo, RenderGeometry::MAX_VERTICES * sizeof(Vertex), nullptr, GL_DYNAMIC_STORAGE_BIT);
    glNamedBufferStorage(ebo, RenderGeometry::MAX_INDICES * sizeof(unsigned int), nullptr, GL_DYNAMIC_STORAGE_BIT);

    glVertexArrayVertexBuffer(vao, VERTEX_SLOT_0, vbo, 0, sizeof(Vertex));
    glVertexArrayElementBuffer(vao, ebo);

    glEnableVertexArrayAttrib(vao, Loc::position);
    glVertexArrayAttribFormat(vao, Loc::position, COMPONENTS_VEC2, GL_FLOAT, GL_FALSE, offsetof(Vertex, x));
    glVertexArrayAttribBinding(vao, Loc::position, VERTEX_SLOT_0);
    //
    glEnableVertexArrayAttrib(vao, Loc::texcoord);
    glVertexArrayAttribFormat(vao, Loc::texcoord, COMPONENTS_VEC2, GL_FLOAT, GL_FALSE, offsetof(Vertex, u));
    glVertexArrayAttribBinding(vao, Loc::texcoord, VERTEX_SLOT_0);
    //
    glEnableVertexArrayAttrib(vao, Loc::color);
    glVertexArrayAttribFormat(vao, Loc::color, GL_BGRA, GL_UNSIGNED_BYTE, GL_TRUE, offsetof(Vertex, color));
    glVertexArrayAttribBinding(vao, Loc::color, VERTEX_SLOT_0);
    //
    glEnableVertexArrayAttrib(vao, Loc::local_tex);
    glVertexArrayAttribFormat(vao, Loc::local_tex, COMPONENTS_VEC2, GL_FLOAT, GL_FALSE, offsetof(Vertex, tx));
    glVertexArrayAttribBinding(vao, Loc::local_tex, VERTEX_SLOT_0);

    std::vector<unsigned int> indices;
    indices.reserve(RenderGeometry::MAX_INDICES);
    unsigned int offset = 0;
    for (size_t i = 0; i < RenderGeometry::MAX_SPRITES; ++i) {
        indices.insert(indices.end(), { offset + 0, offset + 1, offset + 2, offset + 3, offset + 0, offset + 2 });
        offset += 4;
    }
    glNamedBufferSubData(ebo, 0, indices.size() * sizeof(unsigned int), indices.data());
    glBindVertexArray(vao);

    createLightmap(size);
    logger.info("GLAD initialized");
}

GLBackend::~GLBackend() {
    destroyLightmap();
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    if (uboView != 0)
        glDeleteBuffers(1, &uboView);
}

void GLBackend::beginFrame() {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

void GLBackend::resize(const IntPoint size) {
    viewportSize = size;
    glViewport(0, 0, size.x, size.y);
    if (size != lightmapSize) {
        destroyLightmap();
        createLightmap(size);
    }
}

void GLBackend::createLightmap(const IntPoint size) {
    lightmapSize = size;
    glCreateFramebuffers(1, &lightmapFBO);
    glCreateTextures(GL_TEXTURE_2D, 1, &lightmapTexture);
    glTextureStorage2D(lightmapTexture, 1, GL_RGB8, size.x, size.y);
    glTextureParameteri(lightmapTexture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(lightmapTexture, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(lightmapTexture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(lightmapTexture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glNamedFramebufferTexture(lightmapFBO, GL_COLOR_ATTACHMENT0, lightmapTexture, 0);
    if (glCheckNamedFramebufferStatus(lightmapFBO, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Framebuffer is not complete!");
}

void GLBackend::destroyLightmap() {
    if (lightmapFBO) glDeleteFramebuffers(1, &lightmapFBO);
    if (lightmapTexture) glDeleteTextures(1, &lightmapTexture);
    lightmapFBO = 0;
    lightmapTexture = 0;
}

void GLBackend::setRenderTarget(const RenderTarget target) {
    if (target == RenderTarget::lightmap) {
        glBindFramebuffer(GL_FRAMEBUFFER, lightmapFBO);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTextureUnit(1, lightmapTexture);
    }
}

void GLBackend::setProgram(const uintptr_t program, const Pipeline& pipeline) {
    glUseProgram(static_cast<GLuint>(program));
    glEnable(GL_BLEND);
    glBlendFunc(pipeline.srcBlend.v, pipeline.dstBlend.v);
}

void GLBackend::setTexture(const uintptr_t texture) {
    constexpr unsigned int SLOT = 0;
    glBindTextureUnit(SLOT, static_cast<GLuint>(texture));
}

void GLBackend::setView(const float (&view)[4]) {
    glNamedBufferSubData(uboView, 0, sizeof(view), view);
}

void GLBackend::setScissor(const bool enabled, const IntPoint pos, const IntPoint size) {
    if (!enabled)
        return glDisable(GL_SCISSOR_TEST);
    glEnable(GL_SCISSOR_TEST);
    const int glPosY = viewportSize.y - (pos.y + size.y);
    glScissor(pos.x, glPosY, size.x, size.y);
}

void GLBackend::drawSprites(const Vertex* vertices, const size_t spriteCount) {
    glNamedBufferSubData(vbo, 0, spriteCount * 4 * sizeof(Vertex), vertices);
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(spriteCount * 6), GL_UNSIGNED_INT, nullptr);
}

Image GLBackend::readPixels() {
    const int width = viewportSize.x;
    const int height = viewportSize.y;
    constexpr int CHANNELS = 4;
    std::vector<uint8_t> imageData(size_t(width) * height * CHANNELS);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    GLint oldAlignment;
    glGetIntegerv(GL_PACK_ALIGNMENT, &oldAlignment);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, imageData.data());
    glPixelStorei(GL_PACK_ALIGNMENT, oldAlignment);
    //
    const size_t rowBytes = size_t(width) * CHANNELS;
    uint8_t* pixels = imageData.data();
    for (int i = 0; i < height / 2; ++i) {
        uint8_t* topRow = pixels + size_t(i) * rowBytes;
        uint8_t* bottomRow = pixels + size_t(height - 1 - i) * rowBytes;
        std::swap_ranges(topRow, topRow + rowBytes, bottomRow);
    }
    return Image(width, height, CHANNELS, std::move(imageData));
}

static constexpr GLenum toGLMinFilter(ScaleMode mode) noexcept {
    switch (mode) {
    case ScaleMode::nearest:            return GL_NEAREST;
    case ScaleMode::nearest_hard_mip:   return GL_NEAREST_MIPMAP_NEAREST;
    case ScaleMode::nearest_smooth_mip: return GL_NEAREST_MIPMAP_LINEAR;
    case ScaleMode::linear:             return GL_LINEAR;
    case ScaleMode::linear_hard_mip:    return GL_LINEAR_MIPMAP_NEAREST;
    case ScaleMode::linear_smooth_mip:
    case ScaleMode::anisotropic:        return GL_LINEAR_MIPMAP_LINEAR;
    }
    return GL_NEAREST;
}

static constexpr GLenum toGLMagFilter(ScaleMode mode) noexcept {
    switch (mode) {
    case ScaleMode::nearest:
    case ScaleMode::nearest_hard_mip:
    case ScaleMode::nearest_smooth_mip:
        return GL_NEAREST;
    default:
        return GL_LINEAR;
    }
}

static constexpr GLenum toGLWrapMode(WrapMode mode) noexcept {
    switch (mode) {
    case WrapMode::repeat:          return GL_REPEAT;
    case WrapMode::clamp_to_edge:   return GL_CLAMP_TO_EDGE;
    case WrapMode::mirrored_repeat: return GL_MIRRORED_REPEAT;
    case WrapMode::clamp_to_border: return GL_CLAMP_TO_BORDER;
    }
    return GL_CLAMP_TO_EDGE;
}

static constexpr GLenum internalFormatForChannels(int channels) noexcept {
    switch (channels) {
    case 1:  return GL_R8;
    case 2:  return GL_RG8;
    case 3:  return GL_RGB8;
    default: return GL_RGBA8;
    }
}

static constexpr GLenum formatForChannels(int channels) noexcept {
    switch (channels) {
    case 1:  return GL_RED;
    case 2:  return GL_RG;
    case 3:  return GL_RGB;
    default: return GL_RGBA;
    }
}

static constexpr bool usesMipmaps(ScaleMode mode) noexcept {
    return mode != ScaleMode::nearest && mode != ScaleMode::linear;
}
static constexpr bool usesAnisotropy(ScaleMode min, ScaleMode mag) noexcept {
    return min == ScaleMode::anisotropic || mag == ScaleMode::anisotropic;
}

static constexpr GLsizei calcMipLevels(int width, int height) noexcept {
    const unsigned int maxDim = static_cast<unsigned int>(mh::max(width, height));
    return maxDim > 0 ? static_cast<GLsizei>(std::bit_width(maxDim)) : 1;
}

uintptr_t GLBackend::createTexture(const Image& image, const ScaleMode minFilter,
    const ScaleMode magFilter, const WrapMode wrapMode, const float maxAnisotropy)
{
    GLuint textureID = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &textureID);
    //
    const bool hasMipmaps = usesMipmaps(minFilter);
    const GLsizei mipLevels = hasMipmaps ? calcMipLevels(image.width, image.height) : 1;
    //
    glTextureStorage2D(textureID, mipLevels, internalFormatForChannels(image.channels), image.width, image.height);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTextureSubImage2D(textureID, 0, 0, 0, image.width, image.height,
        formatForChannels(image.channels), GL_UNSIGNED_BYTE, image.data.data());
    if (hasMipmaps)
        glGenerateTextureMipmap(textureID);
    glTextureParameteri(textureID, GL_TEXTURE_MIN_FILTER, toGLMinFilter(minFilter));
    glTextureParameteri(textureID, GL_TEXTURE_MAG_FILTER, toGLMagFilter(magFilter));
    glTextureParameteri(textureID, GL_TEXTURE_WRAP_S, toGLWrapMode(wrapMode));
    glTextureParameteri(textureID, GL_TEXTURE_WRAP_T, toGLWrapMode(wrapMode));
    //
    if (usesAnisotropy(minFilter, magFilter) && maxAnisotropy > 1.f) {
        GLfloat hwMaxAnisotropy = 1.f;
        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &hwMaxAnisotropy);
        glTextureParameterf(textureID, GL_TEXTURE_MAX_ANISOTROPY, std::min(maxAnisotropy, hwMaxAnisotropy));
    }
    return textureID;
}

void GLBackend::destroyTexture(const uintptr_t texture) {
    const GLuint id = static_cast<GLuint>(texture);
    glDeleteTextures(1, &id);
}

static GLuint compileShader(const GLenum type, const std::filesystem::path& path) {
    const std::string source = io::readFile(path, io::Log::only_error);
    const char* sourcePtr = source.c_str();

    const GLuint shaderID = glCreateShader(type);
    glShaderSource(shaderID, 1, &sourcePtr, nullptr);
    glCompileShader(shaderID);

    GLint success;
    glGetShaderiv(shaderID, GL_COMPILE_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetShaderInfoLog(shaderID, 512, nullptr, infoLog);
        logger.error("Shader Compilation Error '{}':\n{}", path.string(), infoLog);
    }
    return shaderID;
}

uintptr_t GLBackend::createProgram(const std::filesystem::path& vertexPath,
    const std::filesystem::path& fragmentPath, const Pipeline&)
{
    const GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexPath);
    const GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentPath);

    const GLuint programID = glCreateProgram();
    glAttachShader(programID, vertexShader);
    glAttachShader(programID, fragmentShader);
    glLinkProgram(programID);

    GLint success;
    glGetProgramiv(programID, GL_LINK_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetProgramInfoLog(programID, 512, nullptr, infoLog);
        logger.error("Shader Program Linking Error: '{}'+'{}'\n{}", vertexPath.string(), fragmentPath.string(), infoLog);
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    return programID;
}

void GLBackend::destroyProgram(const uintptr_t program) {
    glDeleteProgram(static_cast<GLuint>(program));
}
