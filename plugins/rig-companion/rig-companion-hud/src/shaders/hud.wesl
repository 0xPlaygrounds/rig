// Every shape of the HUD as a signed distance field. One material, one storage
// buffer, one quad per primitive; `MeshTag` picks the primitive.
//
// Shapes are composited internally in straight-alpha sRGB and handed to the
// blender as linear, which is what the 2d pass expects.
import bevy_sprite_render::mesh2d::{
    functions as mesh_functions,
    view_bindings::view,
};

struct Prim {
    center: vec2<f32>,
    half_size: vec2<f32>,
    pad: f32,
    rot: f32,
    radius: f32,
    kind: f32,
    fill_a: vec4<f32>,
    fill_b: vec4<f32>,
    stroke: vec4<f32>,
    stroke_w: f32,
    shadow: f32,
    opacity: f32,
    time: f32,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
    clip: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<storage, read> prims: array<Prim>;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct Varying {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) screen: vec2<f32>,
    @location(2) @interpolate(flat) id: u32,
};

fn rotate(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

@vertex
fn vertex(v: Vertex) -> Varying {
    let id = mesh_functions::get_tag(v.instance_index);
    let prim = prims[id];
    // The mesh is a unit square; the primitive itself says where it goes.
    let local = v.position.xy * 2.0 * (prim.half_size + vec2<f32>(prim.pad));
    let screen = prim.center + rotate(local, prim.rot);
    let z = mesh_functions::get_world_from_local(v.instance_index)[3].z;
    var out: Varying;
    out.clip_position = view.clip_from_world * vec4<f32>(screen.x, -screen.y, z, 1.0);
    out.local = local;
    out.screen = screen;
    out.id = id;
    return out;
}

// ---- distances --------------------------------------------------------------

fn sd_box(p: vec2<f32>, half_size: vec2<f32>, r: f32) -> f32 {
    let rr = min(r, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(rr);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - rr;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_triangle(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    let e0 = b - a; let e1 = c - b; let e2 = a - c;
    let v0 = p - a; let v1 = p - b; let v2 = p - c;
    let q0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
    let q1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
    let q2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
    let s = sign(e0.x * e2.y - e0.y * e2.x);
    let d = min(min(
        vec2<f32>(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
        vec2<f32>(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))),
        vec2<f32>(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
}

// Circle of radius r1 at the origin swept into one of radius r2 at (0, h).
fn sd_drop(p_in: vec2<f32>, r1: f32, r2: f32, h: f32) -> f32 {
    let p = vec2<f32>(abs(p_in.x), p_in.y);
    let b = (r1 - r2) / h;
    let a = sqrt(1.0 - b * b);
    let k = dot(p, vec2<f32>(-b, a));
    if (k < 0.0) { return length(p) - r1; }
    if (k > a * h) { return length(p - vec2<f32>(0.0, h)) - r2; }
    return dot(p, vec2<f32>(a, b)) - r1;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn bezier(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, t: f32) -> vec2<f32> {
    let u = 1.0 - t;
    return a * u * u + b * 2.0 * u * t + c * t * t;
}

// Distance to a quadratic curve up to parameter `upto`, and where on it.
fn sd_curve(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, upto: f32) -> vec2<f32> {
    var best = vec2<f32>(1e9, 0.0);
    var prev = a;
    for (var i = 1; i <= 18; i++) {
        let t = upto * f32(i) / 18.0;
        let q = bezier(a, b, c, t);
        let pa = p - prev;
        let ba = q - prev;
        let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
        let d = length(pa - ba * h);
        if (d < best.x) { best = vec2<f32>(d, upto * (f32(i) - 1.0 + h) / 18.0); }
        prev = q;
    }
    return best;
}

// ---- compositing --------------------------------------------------------------

// Coverage of a shape at distance d, one pixel wide.
fn cover(d: f32, px: f32) -> f32 {
    return clamp(0.5 - d / px, 0.0, 1.0);
}

// Straight-alpha source-over.
fn over(dst: vec4<f32>, src: vec4<f32>) -> vec4<f32> {
    let a = src.a + dst.a * (1.0 - src.a);
    if (a <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>((src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / a, a);
}

fn paint(dst: vec4<f32>, color: vec4<f32>, coverage: f32) -> vec4<f32> {
    return over(dst, vec4<f32>(color.rgb, color.a * coverage));
}

fn soft(d: f32, blur: f32) -> f32 {
    let x = clamp(1.0 - max(d, 0.0) / max(blur, 0.001), 0.0, 1.0);
    return x * x;
}

fn panel(q: Prim, d: f32, d_shadow: f32, p: vec2<f32>, px: f32) -> vec4<f32> {
    var c = vec4<f32>(0.0);
    if (q.shadow > 0.0) {
        c = paint(c, vec4<f32>(0.0, 0.0, 0.0, 0.34), soft(d_shadow, q.shadow));
    }
    let k = clamp(p.y / max(q.half_size.y, 0.001) * 0.5 + 0.5, 0.0, 1.0);
    c = paint(c, mix(q.fill_a, q.fill_b, k), cover(d, px));
    if (q.stroke_w > 0.0) {
        c = paint(c, q.stroke, cover(abs(d + q.stroke_w * 0.5) - q.stroke_w * 0.5, px));
    }
    return c;
}

// A pen stroke with a dark halo, legible on any background.
fn pen(q: Prim, d: f32, px: f32) -> vec4<f32> {
    let edge = d - q.stroke_w * 0.5;
    var c = vec4<f32>(0.0, 0.0, 0.0, 0.42 * soft(edge, q.shadow));
    c = paint(c, vec4<f32>(1.0, 1.0, 1.0, 0.85 * q.stroke.a), cover(edge - 1.3, px));
    return paint(c, vec4<f32>(q.stroke.rgb, 1.0), cover(edge, px) * q.stroke.a);
}

const TAU: f32 = 6.2831853;

// Turn, 0..1, clockwise from twelve o'clock.
fn turn(p: vec2<f32>) -> f32 {
    return fract(atan2(p.x, -p.y) / TAU + 1.0);
}

// ---- icons ---------------------------------------------------------------------

fn icon(id: i32, p: vec2<f32>, time: f32, px: f32) -> f32 {
    switch id {
        case 1: { return cover(sd_box(p, vec2<f32>(0.92), 0.3), px); }
        case 2: { return cover(sd_box(vec2<f32>(abs(p.x) - 0.48, p.y), vec2<f32>(0.26, 0.92), 0.16), px); }
        case 3: {
            return cover(sd_triangle(p, vec2<f32>(-0.5, -0.8), vec2<f32>(0.85, 0.0), vec2<f32>(-0.5, 0.8)) - 0.14, px);
        }
        case 4: {
            let d = min(sd_segment(p, vec2<f32>(-0.8, 0.05), vec2<f32>(-0.2, 0.65)),
                        sd_segment(p, vec2<f32>(-0.2, 0.65), vec2<f32>(0.85, -0.6)));
            return cover(d - 0.19, px);
        }
        case 5: {
            let q = abs(p);
            return cover(sd_segment(q, vec2<f32>(0.0), vec2<f32>(0.68)) - 0.18, px);
        }
        case 6: {
            let bar = sd_segment(p, vec2<f32>(0.0, -0.72), vec2<f32>(0.0, 0.12)) - 0.21;
            return cover(min(bar, length(p - vec2<f32>(0.0, 0.76)) - 0.24), px);
        }
        case 7: {
            // A comet chasing its own tail.
            let a = fract(turn(p) - time * 1.15);
            let ring = abs(length(p) - 0.82) - 0.19;
            return cover(ring, px) * smoothstep(0.08, 1.0, a);
        }
        default: {
            let body = sd_box(p - vec2<f32>(0.0, 0.32), vec2<f32>(0.72, 0.58), 0.16);
            let bow = max(abs(length(p - vec2<f32>(0.0, -0.28)) - 0.44) - 0.13, p.y + 0.2);
            return cover(min(body, bow), px);
        }
    }
}

// ---- the companion ---------------------------------------------------------------

// Half fox, half falling drop: the tip of the drop is the snout. Units are
// head radii, y down.
fn fox(q: Prim, p_in: vec2<f32>, px: f32) -> vec4<f32> {
    // Squash and stretch along the direction of travel (undo the quad's tilt).
    let dir = q.p3.w - q.rot;
    var p = rotate(p_in, -dir);
    p = vec2<f32>(p.x / (1.0 + q.p3.z), p.y * (1.0 + q.p3.z * 0.8));
    p = rotate(p, dir);

    let happy = q.p2.z > 0.5 && q.p2.z < 1.5;
    let sad = q.p2.z > 1.5;

    // Tail, swinging about its root.
    let root = vec2<f32>(0.42, 0.62);
    let tp = rotate(p - root, -q.p2.x);
    let curve = sd_curve(tp, vec2<f32>(0.0), vec2<f32>(1.05, 0.52), vec2<f32>(1.02, -0.62), 1.0);
    let u = curve.y;
    let fluff = 0.10 + 0.34 * sin(pow(u, 0.72) * 3.0);
    let d_tail = curve.x - fluff;

    // Ears lean outwards and fold with q.p3.xy.
    let m = vec2<f32>(abs(p.x), p.y);
    let fold = select(q.p3.y, q.p3.x, p.x < 0.0);
    let down = clamp(-fold, 0.0, 1.0);
    let ear = mix(vec2<f32>(0.77, -1.30 - 0.12 * max(fold, 0.0)), vec2<f32>(1.22, -0.62), down);
    let d_ear = sd_triangle(m, vec2<f32>(0.12, -0.66), vec2<f32>(0.80, -0.24), ear) - 0.09;
    let inner_tip = mix(ear, vec2<f32>(0.55, -0.45), 0.24);
    let d_inner = sd_triangle(m, vec2<f32>(0.36, -0.68), vec2<f32>(0.74, -0.44), inner_tip) - 0.03;

    // Head: a wide drop pointing down.
    let hp = vec2<f32>(p.x * 0.90, p.y + 0.06);
    let ruff = length((m - vec2<f32>(0.70, 0.27)) * vec2<f32>(0.92, 1.15)) - 0.25;
    let d_head = smin(sd_drop(hp, 0.86, 0.17, 0.98), ruff, 0.30);
    let d_face = smin(d_head, d_ear, 0.16);
    let d_all = min(d_face, d_tail);

    var c = vec4<f32>(0.0);
    // State aura, then a real shadow, then a white sticker edge.
    c = paint(c, vec4<f32>(q.stroke.rgb, 0.55 * q.shadow), pow(clamp(1.0 - max(d_all, 0.0) / 1.05, 0.0, 1.0), 2.6));
    let ps = p - vec2<f32>(0.0, 0.12);
    let d_drop = min(sd_drop(vec2<f32>(ps.x * 0.90, ps.y + 0.06), 0.86, 0.17, 0.98), d_tail + 0.05);
    c = paint(c, vec4<f32>(0.05, 0.03, 0.06, 0.40), soft(d_drop, 0.34));
    c = paint(c, vec4<f32>(1.0, 1.0, 1.0, 1.0), cover(d_all - 0.075, px));

    // Tail behind the head.
    let fur_tail = mix(q.fill_b, q.fill_a, clamp(0.25 + u * 0.7, 0.0, 1.0));
    let zig = 0.045 * sin(atan2(tp.y, tp.x) * 21.0);
    let cream = vec4<f32>(1.0, 0.955, 0.90, 1.0);
    var tail = mix(fur_tail, cream, smoothstep(-0.02, 0.02, u - 0.66 + zig));
    tail = vec4<f32>(tail.rgb * (1.0 - 0.18 * smoothstep(-0.32, 0.0, d_tail)), 1.0);
    c = paint(c, tail, cover(d_tail, px));
    c = paint(c, vec4<f32>(0.25, 0.06, 0.02, 0.30), cover(d_tail, px) * soft(d_face, 0.26));

    // Fur, lit from the upper left.
    let lit = clamp(0.5 - 0.42 * p.y - 0.26 * p.x, 0.0, 1.0);
    var fur = mix(q.fill_b, q.fill_a, lit);
    fur = vec4<f32>(mix(fur.rgb, vec3<f32>(0.36, 0.13, 0.10), 0.85 * smoothstep(-0.84, -1.22, p.y) * step(0.1, -d_ear + 0.1)), 1.0);
    let head_cover = cover(d_face, px);
    var body = fur;
    body = paint(body, vec4<f32>(0.42, 0.16, 0.14, 0.9), cover(d_inner, px));

    // Cream cheeks, split by the blaze running down to the nose.
    let cheek = length((m - vec2<f32>(0.56, 0.42)) * vec2<f32>(1.0, 1.02)) - 0.56;
    let muzzle = sd_drop(vec2<f32>(p.x, p.y - 0.44), 0.30, 0.16, 0.55);
    let blaze = sd_triangle(m, vec2<f32>(-0.02, -0.7), vec2<f32>(0.30, -0.42), vec2<f32>(-0.02, 0.72)) - 0.05;
    let d_cream = max(smin(cheek, muzzle, 0.22), -blaze);
    body = paint(body, cream, smoothstep(0.03, -0.03, d_cream));
    // Soft blush and a rim of shade to round the head.
    let blush = length((m - vec2<f32>(0.64, 0.34)) * vec2<f32>(1.0, 1.5));
    body = paint(body, vec4<f32>(1.0, 0.45, 0.42, 0.42), smoothstep(0.24, 0.02, blush));
    body = vec4<f32>(body.rgb * (1.0 - 0.20 * smoothstep(-0.30, 0.0, d_face)), 1.0);
    let gloss = length(rotate(p - vec2<f32>(-0.38, -0.56), 0.55) * vec2<f32>(1.0, 2.1));
    body = paint(body, vec4<f32>(1.0, 1.0, 1.0, 0.34), smoothstep(0.34, 0.06, gloss));

    // A band of light sweeps across while thinking.
    if (q.p2.w >= 0.0) {
        let x = p.x * 0.90 + p.y * 0.42 - mix(-1.9, 1.9, q.p2.w);
        let band = exp(-x * x * 16.0);
        body = paint(body, vec4<f32>(0.80, 0.90, 1.0, 0.78), band);
    }

    // Eyes.
    let side = select(1.0, -1.0, p.x < 0.0);
    let eye_c = vec2<f32>(0.385, 0.02);
    let e = m - eye_c;
    let r_eye = 0.315;
    if (happy) {
        let arc = max(abs(length(e - vec2<f32>(0.0, 0.12)) - 0.24) - 0.055, e.y - 0.05);
        body = paint(body, vec4<f32>(0.16, 0.08, 0.10, 1.0), cover(arc, px));
    } else {
        let d_eye = length(e) - r_eye;
        // A shut eye is a curved line, not a covered ball.
        let shut = smoothstep(0.62, 0.95, q.p2.y);
        body = paint(body, vec4<f32>(0.20, 0.08, 0.07, 1.0 - shut), cover(d_eye - 0.055, px));
        var ball = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        let look = select(q.p1.zw, q.p1.xy, p.x < 0.0);
        let r_pupil = 0.165;
        let ep = vec2<f32>(p.x - side * eye_c.x, p.y - eye_c.y) - look * (r_eye - r_pupil - 0.02);
        ball = vec4<f32>(ball.rgb * (1.0 - 0.16 * smoothstep(-0.02, -0.30, e.y)), 1.0);
        ball = paint(ball, vec4<f32>(0.09, 0.07, 0.12, 1.0), cover(length(ep) - r_pupil, px));
        ball = paint(ball, vec4<f32>(1.0, 1.0, 1.0, 0.95), cover(length(ep - vec2<f32>(-0.055, -0.065)) - 0.052, px));
        ball = paint(ball, vec4<f32>(1.0, 1.0, 1.0, 0.45), cover(length(ep - vec2<f32>(0.06, 0.055)) - 0.028, px));
        // Lids close from above; when upset they slant like worried brows.
        var lid = mix(-r_eye - 0.04, r_eye + 0.04, q.p2.y);
        if (sad) { lid = max(lid, -0.13) + (m.x - eye_c.x) * 0.55; }
        ball = paint(ball, vec4<f32>(fur.rgb * 0.88, 1.0), cover(e.y - lid, px));
        let crease = abs(e.y - lid) - 0.024;
        ball = paint(ball, vec4<f32>(0.20, 0.08, 0.07, 1.0), cover(crease, px) * step(0.02, q.p2.y + select(0.0, 1.0, sad)));
        body = paint(body, ball, cover(d_eye, px) * (1.0 - shut));
        let lash = max(abs(length(e + vec2<f32>(0.0, 0.14)) - 0.29) - 0.042, -(e.y - 0.0));
        body = paint(body, vec4<f32>(0.20, 0.08, 0.07, shut), cover(lash, px));
    }

    // Nose and mouth.
    let nose = (length((p - vec2<f32>(0.0, 0.70)) * vec2<f32>(1.0, 1.35)) - 0.135) * 0.8;
    body = paint(body, vec4<f32>(0.14, 0.08, 0.11, 1.0), cover(nose, px));
    body = paint(body, vec4<f32>(1.0, 1.0, 1.0, 0.6), cover(length(p - vec2<f32>(-0.045, 0.655)) - 0.034, px));
    // Two little arcs that meet under the nose; upside down when upset.
    let flip = select(1.0, -1.0, sad);
    let lip = vec2<f32>(m.x - 0.10, (p.y - 0.86) * flip);
    let mouth = max(abs(length(lip) - 0.10) - 0.024, -lip.y);
    body = paint(body, vec4<f32>(0.30, 0.13, 0.14, 0.85), cover(mouth, px));

    return paint(c, body, head_cover);
}

// ---- dispatch ----------------------------------------------------------------------

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fragment(in: Varying) -> @location(0) vec4<f32> {
    let q = prims[in.id];
    let p = in.local;
    // Size of one device pixel in logical units, for one-pixel edges.
    let px = max(length(dpdx(in.screen)), 1e-4);
    if (any(in.screen < q.clip.xy) || any(in.screen > q.clip.zw)) { discard; }

    var c = vec4<f32>(0.0);
    switch i32(q.kind) {
        case 0: {
            let d = sd_box(p, q.half_size, q.radius);
            let ds = sd_box(p - vec2<f32>(0.0, q.shadow * 0.3), q.half_size, q.radius);
            c = panel(q, d, ds, p, px);
        }
        case 1: {
            let d = abs(length(p) - q.half_size.x) - q.stroke_w * 0.5;
            var k = cover(d, px);
            let span = q.p1.y - q.p1.x;
            if (span < 0.9995) {
                // Round both ends of a partial ring.
                let a = turn(p);
                let r = q.half_size.x;
                let head = vec2<f32>(sin(q.p1.y * TAU), -cos(q.p1.y * TAU)) * r;
                let caps = min(length(p - vec2<f32>(0.0, -r)), length(p - head)) - q.stroke_w * 0.5;
                k = max(k * step(a, q.p1.y), cover(caps, px)) * step(0.001, span);
            }
            c = vec4<f32>(q.stroke.rgb, q.stroke.a * k);
        }
        case 2: { c = fox(q, p / q.half_size.x, px / q.half_size.x); }
        case 3: {
            let a = q.p1.xy;
            let b = q.p3.xy;
            let tip = q.p1.zw;
            let grow = clamp(q.p2.x, 0.02, 1.0);
            var d = sd_curve(p, a, b, tip, grow).x;
            // Head, aligned with the curve where the pen currently is.
            let at = bezier(a, b, tip, grow);
            let dir = normalize(at - bezier(a, b, tip, max(grow - 0.06, 0.0)) + vec2<f32>(1e-4, 0.0));
            let len = min(18.0, 0.42 * length(tip - a) + 4.0) * smoothstep(0.05, 0.5, grow);
            d = min(d, sd_segment(p, at, at + rotate(-dir, 0.52) * len));
            d = min(d, sd_segment(p, at, at + rotate(-dir, -0.52) * len));
            c = pen(q, d, px);
        }
        case 4: {
            // A quick hand-drawn loop: it wanders, and overlaps its own start.
            let r = q.half_size.x;
            let a = turn(rotate(p, 0.5));
            let sway = min(r * 0.045, 4.0);
            let laps = q.p2.x * 1.08;
            let first = abs(length(p) - (r + sway * sin(a * 11.0 + 0.6) - sway * a));
            let second = abs(length(p) - (r + sway * sin(a * 9.0 + 2.2) + sway * 0.9));
            var d = select(1e5, first, a <= laps);
            d = min(d, select(1e5, second, a <= laps - 1.0));
            c = pen(q, d, px);
        }
        case 5: {
            let on = step(turn(p / max(q.half_size, vec2<f32>(1.0))), q.p2.x + 0.001);
            c = pen(q, abs(sd_box(p, q.half_size, q.radius)), px) * vec4<f32>(1.0, 1.0, 1.0, on);
        }
        case 6: {
            let reach = mix(-q.half_size.x, q.half_size.x, q.p2.x);
            let rough = 1.4 * sin(p.x * 0.11) + 0.8 * sin(p.x * 0.37);
            let d = sd_box(p + vec2<f32>(0.0, rough * 0.5), q.half_size, q.radius);
            let edge = 0.86 + 0.28 * smoothstep(5.0, 0.0, -d);
            c = vec4<f32>(q.fill_a.rgb, min(q.fill_a.a * edge, 1.0) * cover(d, px) * cover(p.x - reach, 6.0));
        }
        case 7: {
            // The tail is a triangle from the body to its tip, melted in.
            let tip = q.p1.xy;
            let up = abs(tip.y) / q.half_size.y > abs(tip.x) / q.half_size.x;
            let along = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), up);
            let foot = clamp(tip, -q.half_size + vec2<f32>(5.0), q.half_size - vec2<f32>(5.0));
            let tail = sd_triangle(p, foot - along * 9.0, foot + along * 9.0, tip) - 0.8;
            let d = smin(sd_box(p, q.half_size, q.radius), tail, 5.0);
            let ds = sd_box(p - vec2<f32>(0.0, q.shadow * 0.3), q.half_size, q.radius);
            c = panel(q, d, ds, p, px);
        }
        case 8: {
            c = vec4<f32>(q.fill_a.rgb, q.fill_a.a * icon(i32(q.p1.x), p / q.half_size.x, q.time, px / max(q.half_size.x, 0.001)));
        }
        default: {
            let d = length(p) - q.half_size.x;
            c = vec4<f32>(q.fill_a.rgb, q.fill_a.a * max(cover(d, px), 0.5 * soft(d, q.shadow)));
        }
    }
    let a = c.a * q.opacity;
    if (a <= 0.0) { discard; }
    return vec4<f32>(to_linear(c.rgb), a);
}
