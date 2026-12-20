#version 460 core

layout (location = 0) in vec2 v_uv;
layout (location = 1) in vec4 inColor;      // A = time, packed 0..1 -> 0..60 s
layout (location = 2) in vec2 v_pixelSize;  // star size in pixels

layout (location = 0) out vec4 FragColor;

const vec3 COLOR_CORE    = vec3(1.00, 0.95, 0.80);
const vec3 COLOR_SURFACE = vec3(1.00, 0.50, 0.05);
const vec3 COLOR_SPOTS   = vec3(0.20, 0.03, 0.00);
const vec3 COLOR_CORONA  = vec3(1.00, 0.25, 0.01);

const float STAR_RADIUS    = 0.70;
const float ROTATION_SPEED = 0.10;
const float LIMB_POWER     = 0.70;

float hash(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
}

float noise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    return mix(
        mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
            mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
            mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}

float fbm(vec3 p) {
    float val = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; i++) {
        val += amp * noise3D(p);
        p *= 2.03;
        amp *= 0.5;
    }
    return val;
}

void main() {
    float v_time = inColor.a * 60.0;
    vec2 normalizedCoords = v_uv * 2.0 - 1.0;
    float centerDistance = length(normalizedCoords);
    float relativeRadius = centerDistance / STAR_RADIUS;

    if (relativeRadius <= 1.0) {
        float sphereDepth = sqrt(max(0.0, 1.0 - relativeRadius * relativeRadius));
        vec3 surfaceNormal = vec3(normalizedCoords.x / STAR_RADIUS, normalizedCoords.y / STAR_RADIUS, sphereDepth);

        float rotationAngle = v_time * ROTATION_SPEED;
        mat3 yRotationMatrix = mat3(
             cos(rotationAngle), 0.0, sin(rotationAngle),
             0.0,                1.0, 0.0,
            -sin(rotationAngle), 0.0, cos(rotationAngle)
        );
        vec3 spherePos = yRotationMatrix * surfaceNormal;

        float granulationNoise = fbm(spherePos * 10.0 + vec3(0.0, 0.0, v_time * 0.4));
        float granulationFactor = clamp(granulationNoise, 0.0, 1.0);

        vec3 spotWarpVector = vec3(
            fbm(spherePos * 3.5 + vec3(0.0, 0.0, v_time * 0.03)),
            fbm(spherePos * 3.5 + vec3(5.2, 1.3, v_time * 0.03)),
            fbm(spherePos * 3.5 + vec3(1.8, 8.1, v_time * 0.03))
        );
        vec3 warpedSpotPos = spherePos + (spotWarpVector - 0.5) * 0.45;
        float spotNoise = fbm(warpedSpotPos * 2.8);

        float spotPenumbraMask = smoothstep(0.52, 0.58, spotNoise);
        float spotUmbraMask    = smoothstep(0.57, 0.63, spotNoise);

        vec3 surfaceBaseColor = mix(COLOR_SURFACE, COLOR_CORE, granulationFactor);
        vec3 spotColor = mix(COLOR_SURFACE * 0.35, COLOR_SPOTS, spotUmbraMask);
        vec3 surfaceWithSpots = mix(surfaceBaseColor, spotColor, clamp(spotPenumbraMask, 0.0, 1.0));

        float limbDarkening = pow(sphereDepth, LIMB_POWER);
        vec3 finalSurfaceColor = surfaceWithSpots * mix(0.4, 1.0, limbDarkening);

        FragColor = vec4(clamp(finalSurfaceColor, 0.0, 1.0), 1.0);
        return;
    }

    float coronaDistance = relativeRadius - 1.0;
    float polarAngle = atan(normalizedCoords.y, normalizedCoords.x);

    vec3 coronaNoisePos = vec3(cos(polarAngle * 4.0), sin(polarAngle * 4.0), v_time * 0.3);
    float prominenceFactor = fbm(coronaNoisePos * 1.5 + vec3(relativeRadius * 2.0));

    float coronaIntensity = exp(-coronaDistance * 5.0) * (0.8 + prominenceFactor * 0.5);
    float edgeFadeout = 1.0 - smoothstep(1.0 / STAR_RADIUS - 0.1, 1.0 / STAR_RADIUS, relativeRadius);
    float coronaAlpha = clamp(coronaIntensity, 0.0, 1.0) * edgeFadeout;

    vec3 coronaColor = mix(COLOR_CORONA, COLOR_SURFACE, clamp(coronaIntensity, 0.0, 1.0));

    FragColor = vec4(clamp(coronaColor, 0.0, 1.0), coronaAlpha);
}
