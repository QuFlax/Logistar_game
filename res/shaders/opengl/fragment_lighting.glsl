#version 460 core
//
layout (location = 0) in vec2 inTexCoord; // [0, 1] across the light quad
layout (location = 1) in vec4 inColor;    // RGB = color, A = intensivity
//
layout (location = 0) out vec4 fragColor;

void main() {
    vec2 localPos = inTexCoord * 2.0 - vec2(1.0); // [-1, 1]
    float distance = length(localPos);
    float edgeSmoothing = smoothstep(1.0, 0.0, distance);
    vec3 finalRGB = inColor.rgb * inColor.a * edgeSmoothing;
    fragColor = vec4(finalRGB, 1.0);
}
