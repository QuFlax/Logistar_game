#version 460 core
// Shared by every program. Fragment shaders take only what they need.
layout (location = 0) in vec2 inPosition;
layout (location = 1) in vec2 inTexCoord;
layout (location = 2) in vec4 inColor;
layout (location = 3) in vec2 inLocalTex;
//
layout (location = 0) out vec2 outTexCoord;
layout (location = 1) out vec4 outColor;
layout (location = 2) out vec2 outLocalTex;
//
layout(std140, binding = 0) uniform CameraData {
    vec4 view; // xy = scale, zw = offset
};

void main() {
    outTexCoord = inTexCoord;
    outColor = inColor;
    outLocalTex = inLocalTex;
    gl_Position = vec4(inPosition * view.xy + view.zw, 0.0, 1.0);
}
