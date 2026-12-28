//! Ports for tests, shared by the network tests of this crate and of `fffmpeg` (included with
//! `#[path]`): for a listener that another thread or process creates later.
//!
//! Asking the system for a free port and closing it cannot promise anything: the next one who
//! asks may get the same. Here every process has a block of its own, below the range that
//! systems hand out by themselves (from 32768 or 49152), and gives each port away once. The
//! first port of the block is held by a TCP listener for as long as the process lives: that
//! is what reserves the block.
use std::net::{TcpListener, UdpSocket};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

const FIRST: u32 = 10_000;
const BLOCK: u32 = 200;
const BLOCKS: u32 = 110;

static SPAWN: Mutex<()> = Mutex::new(());

/// To be held while a program is started: it could inherit a socket that is just being tried
/// out here, and the port would stay taken for as long as it runs.
#[allow(dead_code)]
pub fn no_sockets() -> MutexGuard<'static, ()> {
    SPAWN.lock().unwrap_or_else(|e| e.into_inner())
}

/// `n` ports in a row, free for TCP and for UDP.
fn free_ports(n: u32) -> u16 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    static BASE: OnceLock<(TcpListener, u32)> = OnceLock::new();
    let _no_spawn = no_sockets();
    let (_, base) = BASE.get_or_init(|| {
        let mut blocks = (0..BLOCKS).map(|i| FIRST + (std::process::id() + i) % BLOCKS * BLOCK);
        blocks.find_map(|b| Some((TcpListener::bind(("127.0.0.1", b as u16)).ok()?, b))).expect("a free block of ports")
    });
    loop {
        let first = NEXT.fetch_add(n, Ordering::Relaxed);
        assert!(first + n <= BLOCK, "all ports of the block are used");
        let free = |i| {
            let at = ("127.0.0.1", (base + first + i) as u16);
            TcpListener::bind(at).is_ok() && UdpSocket::bind(at).is_ok()
        };
        if (0..n).all(free) {
            return (base + first) as u16;
        }
    }
}

#[allow(dead_code)]
pub fn free_port() -> u16 {
    free_ports(1)
}

/// With the next one: RTP and its reports.
#[allow(dead_code)]
pub fn free_pair() -> u16 {
    free_ports(2)
}
