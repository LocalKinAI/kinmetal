//! The network: the card under smoltcp's TCP/IP, at the address QEMU's own little network gives its
//! guest (10.0.2.15, the way out 10.0.2.2), and a handful of TCP sockets all listening on port 80.
use crate::{arch, virtio};
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::tcp;
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpAddress, IpCidr, Ipv4Address};

pub const PORT: u16 = 80;
const SOCKETS: usize = 4;

struct Card(virtio::Net);

pub struct Rx<'a> {
    net: *mut virtio::Net,
    id: u16,
    len: usize,
    life: PhantomData<&'a mut virtio::Net>,
}
pub struct Tx<'a> {
    net: *mut virtio::Net,
    life: PhantomData<&'a mut virtio::Net>,
}

impl RxToken for Rx<'_> {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        // SAFETY: the card outlives the token (the token borrows it)
        let net = unsafe { &mut *self.net };
        let r = f(net.rx_frame(self.id, self.len));
        net.rx_done(self.id);
        r
    }
}
impl TxToken for Tx<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let net = unsafe { &mut *self.net };
        match net.tx_take() {
            Some(id) => {
                let buf = net.tx_buf(id);
                buf[..virtio::HDR].fill(0);
                let r = f(&mut buf[virtio::HDR..virtio::HDR + len]);
                net.tx_send(id, virtio::HDR + len);
                r
            }
            // every buffer is on its way out: the frame is lost, and TCP sends it again
            None => f(&mut vec![0u8; len]),
        }
    }
}
impl Device for Card {
    type RxToken<'a> = Rx<'a>;
    type TxToken<'a> = Tx<'a>;
    fn receive(&mut self, _: Instant) -> Option<(Rx<'_>, Tx<'_>)> {
        let net: *mut virtio::Net = &mut self.0;
        self.0.rx_next().map(|(id, len)| (Rx { net, id, len, life: PhantomData }, Tx { net, life: PhantomData }))
    }
    fn transmit(&mut self, _: Instant) -> Option<Tx<'_>> {
        Some(Tx { net: &mut self.0, life: PhantomData })
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = 1514;
        c
    }
}

fn now() -> Instant {
    Instant::from_micros((arch::ticks() as u128 * 1_000_000 / arch::ticks_per_second() as u128) as i64)
}

pub struct Stack {
    card: Card,
    iface: Interface,
    sockets: SocketSet<'static>,
    pub handles: Vec<SocketHandle>,
}

impl Stack {
    /// The network up, if the machine has a card.
    pub fn new() -> Option<Stack> {
        let mut card = Card(virtio::Net::find()?);
        crate::gic::enable_shared(card.0.irq);
        let mut config = Config::new(HardwareAddress::Ethernet(EthernetAddress(card.0.mac)));
        config.random_seed = arch::ticks();
        let mut iface = Interface::new(config, &mut card, now());
        iface.update_ip_addrs(|a| {
            let _ = a.push(IpCidr::new(IpAddress::v4(10, 0, 2, 15), 24));
        });
        let _ = iface.routes_mut().add_default_ipv4_route(Ipv4Address::new(10, 0, 2, 2));
        let mut sockets = SocketSet::new(Vec::new());
        let handles = (0..SOCKETS)
            .map(|_| sockets.add(tcp::Socket::new(tcp::SocketBuffer::new(vec![0u8; 16 << 10]), tcp::SocketBuffer::new(vec![0u8; 16 << 10]))))
            .collect();
        Some(Stack { card, iface, sockets, handles })
    }

    pub fn mac(&self) -> [u8; 6] {
        self.card.0.mac
    }

    /// Frames in and out. True when something happened to a socket.
    pub fn poll(&mut self) -> bool {
        self.card.0.seen();
        self.iface.poll(now(), &mut self.card, &mut self.sockets) == smoltcp::iface::PollResult::SocketStateChanged
    }

    /// Microseconds until the stack wants to be polled again whatever happens (None: only when a frame comes).
    pub fn delay(&mut self) -> Option<u64> {
        self.iface.poll_delay(now(), &self.sockets).map(|d| d.total_micros())
    }

    pub fn socket(&mut self, h: SocketHandle) -> &mut tcp::Socket<'static> {
        self.sockets.get_mut::<tcp::Socket>(h)
    }

    /// All of `data` to the socket (waiting for room as the other side reads). False: the other side is gone.
    pub fn send(&mut self, h: SocketHandle, data: &[u8]) -> bool {
        let mut at = 0;
        let t0 = arch::seconds();
        while at < data.len() {
            let s = self.socket(h);
            if !s.may_send() {
                return false;
            }
            let n = s.send_slice(&data[at..]).unwrap_or(0);
            at += n;
            self.poll();
            if n == 0 {
                if arch::seconds() - t0 > 30.0 {
                    return false; // nobody reads
                }
                arch::wake_after(2_000);
                crate::gic::wait();
                arch::wake_cancel();
            }
        }
        true
    }
}
