//! Petting with a finger, told apart from carrying.

/// How often a stroke turns back in petting, within how many seconds, and how far each way at least
/// and from where it began at most, in logical pixels.
const TURNS: usize = 3;
const WITHIN: f64 = 1.5;
const LEAST: f64 = 6.0;
const MOST: f64 = 60.0;

/// A finger that moves on a fox. One that turns back on itself again and again and stays near where it
/// began pets her.
#[derive(Clone, Debug)]
pub struct Stroke {
    began: [f64; 2],
    /// The farthest it went this way, and the way, once there is one.
    far: [f64; 2],
    way: Option<[f64; 2]>,
    turned: Vec<f64>,
}

impl Stroke {
    /// A finger that came down here.
    pub fn new(at: [f64; 2]) -> Self {
        Self {
            began: at,
            far: at,
            way: None,
            turned: Vec::new(),
        }
    }

    /// The finger is here at `now`, in seconds. Whether it pets her.
    pub fn moves(&mut self, at: [f64; 2], now: f64) -> bool {
        let to = |from: [f64; 2]| [at[0] - from[0], at[1] - from[1]];
        let [x, y] = to(self.far);
        let long = x.hypot(y);
        let on = self.way.map_or(0.0, |way| way[0] * x + way[1] * y);
        if on > 0.0 || self.way.is_none() && long >= LEAST {
            (self.far, self.way) = (at, Some([x, y].map(|part| part / long)));
        } else if on <= -LEAST {
            (self.far, self.way) = (at, Some([x, y].map(|part| part / long)));
            self.turned.push(now);
        }
        self.turned.retain(|turned| now - turned <= WITHIN);
        let [x, y] = to(self.began);
        self.turned.len() >= TURNS && x.hypot(y) <= MOST
    }
}
