//! Where a connection's packets go: a datagram socket the caller gives.

use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::task::{Context, Poll, ready};

use tokio::io::ReadBuf;
use tokio::net::UdpSocket;

/// One datagram socket, the connection's only path to its peer. Its methods
/// are called with the connection locked: they must not call into that
/// connection's links or drop one, and a waker is woken later, not in the call.
pub trait Socket: Send + 'static {
    /// The address the peer is told to send to: the host candidate.
    fn local(&self) -> SocketAddr;

    /// Read one datagram into `buf`: its length and where it came from. An
    /// error fails the connection.
    fn poll_recv(
        &mut self,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<(usize, SocketAddr)>>;

    /// Send one datagram to `to` without waiting. An error is a lost packet:
    /// the connection counts it and goes on.
    fn send(&mut self, packet: &[u8], to: SocketAddr) -> io::Result<()>;
}

/// A UDP socket of the current Tokio runtime.
pub struct Udp {
    socket: UdpSocket,
    local: SocketAddr,
}

impl Udp {
    /// Bind a port on the address this host sends from by default.
    ///
    /// The address is the one the routing table picks for a destination
    /// outside every network (`192.0.2.1`, reserved for documentation): the
    /// lookup sends no packet.
    ///
    /// # Errors
    ///
    /// The host has no route outwards, or no Tokio runtime is entered.
    ///
    /// # Panics
    ///
    /// As [`Udp::new`].
    pub fn bind() -> io::Result<Self> {
        let route = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        route.connect((Ipv4Addr::new(192, 0, 2, 1), 9))?;
        Self::new(std::net::UdpSocket::bind((route.local_addr()?.ip(), 0))?)
    }

    /// `socket`, bound to one address the peer can reach.
    ///
    /// # Errors
    ///
    /// The socket has no address, or no Tokio runtime is entered.
    ///
    /// # Panics
    ///
    /// In a Tokio runtime built without its I/O driver.
    pub fn new(socket: std::net::UdpSocket) -> io::Result<Self> {
        // Registering a socket panics outside a runtime: ask first.
        tokio::runtime::Handle::try_current().map_err(io::Error::other)?;
        socket.set_nonblocking(true)?;
        let local = socket.local_addr()?;
        let socket = UdpSocket::from_std(socket)?;
        Ok(Self { socket, local })
    }
}

impl Socket for Udp {
    fn local(&self) -> SocketAddr {
        self.local
    }

    fn poll_recv(
        &mut self,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<(usize, SocketAddr)>> {
        let mut read = ReadBuf::new(buf);
        let from = ready!(self.socket.poll_recv_from(cx, &mut read))?;
        Poll::Ready(Ok((read.filled().len(), from)))
    }

    fn send(&mut self, packet: &[u8], to: SocketAddr) -> io::Result<()> {
        self.socket.try_send_to(packet, to).map(drop)
    }
}
