//! What a request's answer is written to: a `Conn`. The handlers of every API (OpenAI's completions, Anthropic's Messages, OpenAI's Responses, Ollama's) write the HTTP answer to one, and
//! ask it whether the client has gone; they do not know whether it is a socket they own (`TcpStream`, the thread-per-connection server of before, kept for the programs that serve with one
//! thread each) or the pipe the async front end (src/server/frontend.rs) pumps to the client's socket (`Piped`).

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc::Sender;

/// Where an answer is written, and whether anyone is still there to read it.
pub trait Conn: Write + Send {
    /// Whether the client has closed its end (a request that waited in line for a reply nobody reads).
    fn gone(&self) -> bool;
    /// The answer is whole: the client has all of it now (a client that reads to the end of the connection is let go), though the handler goes on (a
    /// response run in the background). Nothing more is written.
    fn end(&mut self) {}
    /// Whether the bytes of an answer are counted against a budget as they are made (`take`), before any is written: a managed platform's instance
    /// (`server::platforms`). A connection to a client is not.
    fn counts(&self) -> bool {
        false
    }
    /// `n` more bytes of an answer made and held for this connection's request before they are written: false where they pass its budget, and from then
    /// on `gone` is true, so that the request is stopped as one whose client went.
    fn take(&mut self, _n: usize) -> bool {
        true
    }
    /// The bytes of an answer it may still take (`take`), where it counts them: what a request's sequences may make before they are stopped where the
    /// text is made (`server::Meter`). None where it counts nothing.
    fn left(&self) -> Option<usize> {
        None
    }
    /// Why `gone` is true, as a request stopped for it says (`track_cancel`).
    fn why_gone(&self) -> &'static str {
        "client gone"
    }

    /// The flag that says the client has gone, where the connection has one another thread may read while the answer is made (the request's media read
    /// stop on it: src/server/media.rs); None where it has not.
    fn watch(&self) -> Option<Arc<AtomicBool>> {
        None
    }
}

impl Conn for std::net::TcpStream {
    fn gone(&self) -> bool {
        if self.set_nonblocking(true).is_err() {
            return true;
        }
        let mut b = [0u8; 1];
        let gone = match self.peek(&mut b) {
            Ok(0) => true,
            Ok(_) => false,
            Err(e) => e.kind() != io::ErrorKind::WouldBlock,
        };
        let _ = self.set_nonblocking(false);
        gone
    }

    fn end(&mut self) {
        let _ = self.shutdown(std::net::Shutdown::Both);
    }
}

/// How many chunks an answer may have written that the client has not taken: past it a write waits (a client that reads slowly holds its request's thread, which is what keeps the engine's
/// output from piling up in memory), and the front end's own write timeout ends a client that reads nothing.
pub const PIPE_DEPTH: usize = 64;

/// The pipe from a handler's thread to the front end's task that writes to the client's socket: what is written goes through in order, a write waits where the pipe is full, and ends with an
/// error once the client is gone, which is how a request is cancelled when its client disconnects.
pub struct Piped {
    /// None once the answer is whole (`Conn::end`): the front end's side then sees the pipe end.
    tx: Option<Sender<Vec<u8>>>,
    gone: Arc<AtomicBool>,
}

impl Piped {
    /// A pipe, and the other end: the chunks written, and the flag the pumping side sets when the client has gone.
    pub fn new() -> (Piped, tokio::sync::mpsc::Receiver<Vec<u8>>, Arc<AtomicBool>) {
        let (tx, rx) = tokio::sync::mpsc::channel(PIPE_DEPTH);
        let gone = Arc::new(AtomicBool::new(false));
        (Piped { tx: Some(tx), gone: gone.clone() }, rx, gone)
    }

    /// The whole answer in one piece, without a wait, from the async side itself (an empty pipe takes one).
    pub fn say_now(self, answer: Vec<u8>) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(answer);
        }
    }
}

impl Write for Piped {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.gone.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if buf.is_empty() {
            return Ok(0);
        }
        // (called from a thread of its own, never from the async runtime: this waits for room)
        let Some(tx) = &self.tx else { return Err(io::ErrorKind::BrokenPipe.into()) };
        tx.blocking_send(buf.to_vec()).map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Conn for Piped {
    fn gone(&self) -> bool {
        self.gone.load(Ordering::Relaxed) || self.tx.as_ref().is_none_or(Sender::is_closed)
    }

    fn end(&mut self) {
        self.tx = None;
    }

    fn watch(&self) -> Option<Arc<AtomicBool>> {
        Some(self.gone.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_comes_out_in_order_and_a_closed_end_is_a_gone_client() {
        let (mut p, mut rx, gone) = Piped::new();
        p.write_all(b"one").unwrap();
        p.write_all(b"two").unwrap();
        assert!(!p.gone());
        assert_eq!((rx.blocking_recv().unwrap(), rx.blocking_recv().unwrap()), (b"one".to_vec(), b"two".to_vec()));
        gone.store(true, Ordering::Relaxed);
        assert!(p.gone());
        assert_eq!(p.write(b"x").unwrap_err().kind(), io::ErrorKind::BrokenPipe);
        let (mut q, rx, _) = Piped::new();
        drop(rx);
        assert!(q.gone());
        assert_eq!(q.write(b"x").unwrap_err().kind(), io::ErrorKind::BrokenPipe);
        // an answer that is whole: the other end sees the pipe end, and nothing more is written
        let (mut e, mut rx, _) = Piped::new();
        e.write_all(b"all").unwrap();
        e.end();
        assert_eq!((rx.blocking_recv(), rx.blocking_recv()), (Some(b"all".to_vec()), None));
        assert_eq!(e.write(b"x").unwrap_err().kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn a_write_waits_where_the_client_is_slow_and_goes_on_when_it_reads() {
        let (mut p, mut rx, _) = Piped::new();
        let t = std::thread::spawn(move || {
            for i in 0..(PIPE_DEPTH * 3) {
                p.write_all(format!("{i}").as_bytes()).unwrap();
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(!t.is_finished(), "the writer is held where the pipe is full");
        let mut n = 0;
        while rx.blocking_recv().is_some() {
            n += 1;
            if n == PIPE_DEPTH * 3 {
                break;
            }
        }
        t.join().unwrap();
        assert_eq!(n, PIPE_DEPTH * 3);
    }
}
