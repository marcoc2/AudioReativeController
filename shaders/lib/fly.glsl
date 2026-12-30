// The travelling camera of a layer's camera: block (core/flight.py): u_flown is 1 when there is one.
uniform float u_flown = 0.0;
uniform float u_eye_x = 0.0;
uniform float u_eye_y = 0.0;
uniform float u_eye_z = 0.0;
uniform float u_to_x = 0.0;
uniform float u_to_y = 0.0;
uniform float u_to_z = 0.0;
uniform float u_focal = 1.6;
uniform float u_roll = 0.0;

bool flying() { return u_flown > 0.5; }
vec3 flyEye() { return vec3(u_eye_x, u_eye_y, u_eye_z); }
vec3 flyTo() { return vec3(u_to_x, u_to_y, u_to_z); }

// the picture's point (half short sides from the middle) for a shader whose own lens is ``lens``: leaned, and as close
// as the travelling camera's
vec2 flyUv(vec2 uv, float lens) {
    if (!flying()) return uv;
    float c = cos(u_roll), s = sin(u_roll);
    return vec2(c * uv.x + s * uv.y, c * uv.y - s * uv.x) * lens / u_focal;
}
