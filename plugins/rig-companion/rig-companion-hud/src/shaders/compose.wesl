// Wayland wants alpha multiplied into the *encoded* colour. Bevy blends in
// linear light, so its transparent output is encode(a * c) where compositors
// expect a * encode(c); left alone, every soft edge and shadow glows. Undo and
// redo the multiplication on the right side of the curve.
import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(0) var frame: texture_2d<f32>;

fn encode(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

fn decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let c = textureLoad(frame, vec2<i32>(in.position.xy), 0);
    if (c.a <= 0.0) { return vec4<f32>(0.0); }
    let straight = clamp(c.rgb / c.a, vec3<f32>(0.0), vec3<f32>(1.0));
    // The target encodes on store, so hand it the decoded product.
    return vec4<f32>(decode(encode(straight) * c.a), c.a);
}
