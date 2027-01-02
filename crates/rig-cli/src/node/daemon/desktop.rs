//! The agent's virtual screen socket is independent of its bounded command queue.
use super::*;

impl Desk {
    pub(super) async fn picture(&self, target: &Target, incarnation: &str, after: u64) -> Reply {
        let owner = || async {
            let owners = self.owners.lock().await;
            let row = &owners.get(&target.session)?.row;
            (row.incarnation == incarnation
                && row.agents.iter().any(|agent| agent.agent == target.agent))
            .then_some(row.pid)
        };
        let Some(pid) = owner().await else {
            return Reply::Rejected(Reject::Stale);
        };
        let read = async {
            let path = self.launcher.home().desktop_socket(pid);
            let mut socket = UnixStream::connect(path).await.ok()?;
            let cred = socket.peer_cred().ok()?;
            if cred.uid() != rustix::process::geteuid().as_raw() {
                return None;
            }
            #[cfg(target_os = "linux")]
            if cred.pid().and_then(|n| u32::try_from(n).ok()) != Some(pid) {
                return None;
            }
            let ask = serde_json::to_vec(&(incarnation, &target.agent, after)).ok()?;
            socket.write_all(&ask).await.ok()?;
            socket.shutdown().await.ok()?;
            let frame = socket.read_u64_le().await.ok()?;
            let mut png = String::new();
            socket
                .take(500 * 1024 + 1)
                .read_to_string(&mut png)
                .await
                .ok()?;
            (png.len() <= 500 * 1024).then_some(Reply::Picture { frame, png })
        };
        match timeout(Duration::from_secs(3), read).await {
            Ok(Some(reply)) if owner().await == Some(pid) => reply,
            Ok(_) => Reply::Rejected(Reject::Missing),
            Err(_) => Reply::Rejected(Reject::Busy),
        }
    }
}
