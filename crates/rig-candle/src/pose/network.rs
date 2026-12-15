//! The YOLOv8 pose network: a DarkNet backbone, a feature-pyramid neck and a
//! pose head that predicts one box, one confidence and the COCO keypoints
//! per anchor. The layout and tensor names follow Candle's YOLOv8 example
//! (MIT or Apache-2.0), so its safetensors checkpoints load unchanged.

use candle_core::{D, DType, IndexOp, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder, batch_norm, conv2d, conv2d_no_bias};

/// First and last channel counts and bottlenecks per short block.
/// Intermediate widths double, and long blocks repeat twice.
pub(super) struct Multiples {
    pub(super) stem: usize,
    top: usize,
    repeats: usize,
}

impl Multiples {
    pub(super) const N: Self = Self::new(16, 256, 1);
    pub(super) const S: Self = Self::new(32, 512, 1);
    pub(super) const M: Self = Self::new(48, 576, 2);
    pub(super) const L: Self = Self::new(64, 512, 3);
    pub(super) const X: Self = Self::new(80, 640, 3);

    const fn new(stem: usize, top: usize, repeats: usize) -> Self {
        Self { stem, top, repeats }
    }
}

/// A convolution with its batch norm folded in, then SiLU.
struct ConvBlock(Conv2d);

fn block(vb: VarBuilder, c1: usize, c2: usize, k: usize, stride: usize) -> Result<ConvBlock> {
    let cfg = Conv2dConfig {
        padding: k / 2,
        stride,
        ..Default::default()
    };
    let bn = batch_norm(c2, 1e-3, vb.pp("bn"))?;
    let conv = conv2d_no_bias(c1, c2, k, cfg, vb.pp("conv"))?.absorb_bn(&bn)?;
    Ok(ConvBlock(conv))
}

impl Module for ConvBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        candle_nn::ops::silu(&self.0.forward(xs)?)
    }
}

/// Cross-stage partial block with two convolutions.
struct C2f {
    cv1: ConvBlock,
    cv2: ConvBlock,
    bottlenecks: Vec<[ConvBlock; 2]>,
    residual: bool,
}

impl C2f {
    fn load(vb: VarBuilder, c1: usize, c2: usize, n: usize, residual: bool) -> Result<Self> {
        let c = c2 / 2;
        let mut bottlenecks = Vec::with_capacity(n);
        for index in 0..n {
            let layer = vb.pp(format!("bottleneck.{index}"));
            bottlenecks.push([
                block(layer.pp("cv1"), c, c, 3, 1)?,
                block(layer.pp("cv2"), c, c, 3, 1)?,
            ]);
        }
        Ok(Self {
            cv1: block(vb.pp("cv1"), c1, 2 * c, 1, 1)?,
            cv2: block(vb.pp("cv2"), (2 + n) * c, c2, 1, 1)?,
            bottlenecks,
            residual,
        })
    }
}

impl Module for C2f {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut ys = self.cv1.forward(xs)?.chunk(2, 1)?;
        for [first, second] in &self.bottlenecks {
            let last = ys
                .last()
                .ok_or_else(|| candle_core::Error::Msg("C2f split produced no chunk".into()))?;
            let output = second.forward(&first.forward(last)?)?;
            let next = if self.residual {
                (last + output)?
            } else {
                output
            };
            ys.push(next);
        }
        self.cv2.forward(&Tensor::cat(&ys, 1)?)
    }
}

/// Each backbone stage halves the spatial resolution before its residual block.
struct Stage {
    down: ConvBlock,
    body: C2f,
}

impl Stage {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.body.forward(&self.down.forward(xs)?)
    }
}

pub(super) struct YoloV8Pose {
    stem: [ConvBlock; 2],
    initial: C2f,
    stages: [Stage; 3],
    pool: [ConvBlock; 2],
    up: [C2f; 2],
    down: [(ConvBlock, C2f); 2],
    head: PoseHead,
}

impl YoloV8Pose {
    pub(super) fn load(vb: VarBuilder, m: Multiples, keypoints: usize) -> Result<Self> {
        let Multiples { stem, top, repeats } = m;
        let (base, fine, mid) = (2 * stem, 4 * stem, 8 * stem);
        let net = vb.pp("net");
        let stage = |down: &str, body: &str, input, output, n| -> Result<Stage> {
            Ok(Stage {
                down: block(net.pp(down), input, output, 3, 2)?,
                body: C2f::load(net.pp(body), output, output, n, true)?,
            })
        };
        let fpn = vb.pp("fpn");
        let merge =
            |name: &str, input, output| C2f::load(fpn.pp(name), input, output, repeats, false);
        Ok(Self {
            stem: [
                block(net.pp("b1.0"), 3, stem, 3, 2)?,
                block(net.pp("b1.1"), stem, base, 3, 2)?,
            ],
            initial: C2f::load(net.pp("b2.0"), base, base, repeats, true)?,
            stages: [
                stage("b2.1", "b2.2", base, fine, 2 * repeats)?,
                stage("b3.0", "b3.1", fine, mid, 2 * repeats)?,
                stage("b4.0", "b4.1", mid, top, repeats)?,
            ],
            pool: [
                block(net.pp("b5.0.cv1"), top, top / 2, 1, 1)?,
                block(net.pp("b5.0.cv2"), top * 2, top, 1, 1)?,
            ],
            up: [merge("n1", top + mid, mid)?, merge("n2", mid + fine, fine)?],
            down: [
                (
                    block(fpn.pp("n3"), fine, fine, 3, 2)?,
                    merge("n4", fine + mid, mid)?,
                ),
                (
                    block(fpn.pp("n5"), mid, mid, 3, 2)?,
                    merge("n6", mid + top, top)?,
                ),
            ],
            head: PoseHead::load(vb.pp("head"), [fine, mid, top], keypoints)?,
        })
    }

    /// Spatial pyramid pooling with three chained 5x5 max pools.
    fn pool(&self, xs: &Tensor) -> Result<Tensor> {
        let [reduce, fuse] = &self.pool;
        let pool = |xs: &Tensor| {
            xs.pad_with_zeros(2, 2, 2)?
                .pad_with_zeros(3, 2, 2)?
                .max_pool2d_with_stride(5, 1)
        };
        let xs = reduce.forward(xs)?;
        let x2 = pool(&xs)?;
        let x3 = pool(&x2)?;
        let x4 = pool(&x3)?;
        fuse.forward(&Tensor::cat(&[xs, x2, x3, x4], 1)?)
    }
}

impl Module for YoloV8Pose {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let [first, second] = &self.stem;
        let [fine, mid, coarse] = &self.stages;
        let p3 = {
            let base = self
                .initial
                .forward(&second.forward(&first.forward(xs)?)?)?;
            fine.forward(&base)?
        };
        let p4 = mid.forward(&p3)?;
        let p5 = self.pool(&coarse.forward(&p4)?)?;

        let [up4, up3] = &self.up;
        let [(down4, fuse4), (down5, fuse5)] = &self.down;
        let x = up4.forward(&Tensor::cat(&[upsample(&p5)?, p4], 1)?)?;
        let h3 = up3.forward(&Tensor::cat(&[upsample(&x)?, p3], 1)?)?;
        let h4 = fuse4.forward(&Tensor::cat(&[down4.forward(&h3)?, x], 1)?)?;
        let h5 = fuse5.forward(&Tensor::cat(&[down5.forward(&h4)?, p5], 1)?)?;
        self.head.forward(&[h3, h4, h5])
    }
}

fn upsample(xs: &Tensor) -> Result<Tensor> {
    let (_, _, h, w) = xs.dims4()?;
    xs.upsample_nearest2d(2 * h, 2 * w)
}

/// Two convolution blocks and a plain 1x1 convolution at one scale.
struct Branch(ConvBlock, ConvBlock, Conv2d);

impl Module for Branch {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.2.forward(&self.1.forward(&self.0.forward(xs)?)?)
    }
}

/// Box distribution bins per side.
const BINS: usize = 16;

struct PoseHead {
    dfl: Conv2d,
    boxes: [Branch; 3],
    scores: [Branch; 3],
    keypoints: [Branch; 3],
    count: usize,
}

impl PoseHead {
    fn load(vb: VarBuilder, [fine, mid, top]: [usize; 3], count: usize) -> Result<Self> {
        let scales = |name: &str, hidden, out| -> Result<[Branch; 3]> {
            let branch = |index: usize, input| -> Result<Branch> {
                let layer = vb.pp(format!("{name}.{index}"));
                Ok(Branch(
                    block(layer.pp("0"), input, hidden, 3, 1)?,
                    block(layer.pp("1"), hidden, hidden, 3, 1)?,
                    conv2d(hidden, out, 1, Default::default(), layer.pp("2"))?,
                ))
            };
            Ok([branch(0, fine)?, branch(1, mid)?, branch(2, top)?])
        };
        Ok(Self {
            dfl: conv2d_no_bias(BINS, 1, 1, Default::default(), vb.pp("dfl.conv"))?,
            boxes: scales("cv2", (fine / 4).max(4 * BINS), 4 * BINS)?,
            scores: scales("cv3", fine, 1)?,
            keypoints: scales("cv4", (fine / 4).max(count * 3), count * 3)?,
            count,
        })
    }

    /// `(batch, 4 + 1 + keypoints * 3, anchors)`: box centre and size,
    /// person score, then each keypoint's x, y and visibility.
    fn forward(&self, features: &[Tensor; 3]) -> Result<Tensor> {
        let mut anchors = Vec::with_capacity(3);
        let mut strides = Vec::with_capacity(3);
        for (xs, stride) in features.iter().zip([8, 16, 32]) {
            let (points, scale) = anchor_grid(xs, stride)?;
            anchors.push(points);
            strides.push(scale);
        }
        let anchors = Tensor::cat(&anchors, 0)?.t()?.unsqueeze(0)?;
        let strides = Tensor::cat(&strides, 0)?.unsqueeze(0)?.unsqueeze(1)?;
        let predict = |branches: &[Branch; 3]| {
            let mut outputs = Vec::with_capacity(3);
            for (xs, branch) in features.iter().zip(branches) {
                outputs.push(branch.forward(xs)?.flatten(2, 3)?);
            }
            Tensor::cat(&outputs, 2)
        };

        // Each box side is the expectation of a distribution over BINS distances.
        let distances = {
            let logits = predict(&self.boxes)?;
            let (batch, _, count) = logits.dims3()?;
            let logits = logits.reshape((batch, 4, BINS, count))?.transpose(2, 1)?;
            let weights = candle_nn::ops::softmax(&logits, 1)?;
            self.dfl.forward(&weights)?.reshape((batch, 4, count))?
        };
        let boxes = distance_to_box(&distances, &anchors)?.broadcast_mul(&strides)?;
        let scores = candle_nn::ops::sigmoid(&predict(&self.scores)?)?;

        let keypoints = predict(&self.keypoints)?;
        let (batch, _, count) = keypoints.dims3()?;
        let keypoints = keypoints.reshape((batch, self.count, 3, count))?;
        let positions =
            ((keypoints.i((.., .., 0..2))? * 2.)?.broadcast_add(&anchors.unsqueeze(1)?)? - 0.5)?
                .broadcast_mul(&strides.unsqueeze(1)?)?;
        let visibility = candle_nn::ops::sigmoid(&keypoints.i((.., .., 2..3))?)?;
        let keypoints = Tensor::cat(&[positions, visibility], 2)?.flatten(1, 2)?;
        Tensor::cat(&[boxes, scores, keypoints], 1)
    }
}

/// The cell centres of one feature map, `(h * w, 2)`, and their stride,
/// `(h * w)`.
fn anchor_grid(xs: &Tensor, stride: usize) -> Result<(Tensor, Tensor)> {
    let device = xs.device();
    let (_, _, h, w) = xs.dims4()?;
    let sx = (Tensor::arange(0, w as u32, device)?.to_dtype(DType::F32)? + 0.5)?;
    let sy = (Tensor::arange(0, h as u32, device)?.to_dtype(DType::F32)? + 0.5)?;
    let sx = sx.reshape((1, w))?.repeat((h, 1))?.flatten_all()?;
    let sy = sy.reshape((h, 1))?.repeat((1, w))?.flatten_all()?;
    let points = Tensor::stack(&[&sx, &sy], D::Minus1)?;
    let scale = (Tensor::ones(h * w, DType::F32, device)? * stride as f64)?;
    Ok((points, scale))
}

/// Left-top and right-bottom distances from each anchor to its box centre
/// and size.
fn distance_to_box(distance: &Tensor, anchors: &Tensor) -> Result<Tensor> {
    let lt = distance.i((.., 0..2))?;
    let rb = distance.i((.., 2..4))?;
    let x1y1 = anchors.broadcast_sub(&lt)?;
    let x2y2 = anchors.broadcast_add(&rb)?;
    let centre = ((&x1y1 + &x2y2)? * 0.5)?;
    let size = (&x2y2 - &x1y1)?;
    Tensor::cat(&[centre, size], 1)
}
