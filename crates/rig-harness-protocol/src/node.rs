//! Private storage and local connection of a user node.
//!
//! ```
//! let home = rig_harness_protocol::Home::from_env();
//! assert_eq!(home.node_socket(), home.node().join("control.sock"));
//! ```
use crate::Home;
use std::path::PathBuf;

impl Home {
    /// The private directory of this machine's identity, of who is paired with
    /// it, and of the socket.
    pub fn node(&self) -> PathBuf {
        self.root().join("node")
    }

    /// The private socket for a running agent process's virtual desktop pictures.
    pub fn desktop_socket(&self, pid: u32) -> PathBuf {
        self.node().join(format!("desktop-{pid}"))
    }

    /// The daemon socket for local clients and owners.
    pub fn node_socket(&self) -> PathBuf {
        self.node().join("control.sock")
    }
}
