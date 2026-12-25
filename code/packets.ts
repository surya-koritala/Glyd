// Every packet that leaves for another computer, by its address: for offline.ts, in a container without a network.
//
// Without a network a call to a bare address fails at once and leaves no trace. So the container gets a network device whose other end is this script (a
// tunnel), and the default route for IPv4 and IPv6 goes there: such a call is then sent, is seen here, and reaches nobody. (Linux, 64 bit; needs
// /dev/net/tun and the right to set a route.)
import { dlopen, ptr } from "bun:ffi"

const libc = dlopen("libc.so.6", {
  open: { args: ["ptr", "i32"], returns: "i32" },
  socket: { args: ["i32", "i32", "i32"], returns: "i32" },
  ioctl: { args: ["i32", "u64", "ptr"], returns: "i32" },
  read: { args: ["i32", "ptr", "u64"], returns: "i64" },
}).symbols

const text = (value: string) => new TextEncoder().encode(value + "\0")
const [inet, inet6] = [2, 10]
/** A request about the device: its name, then `rest` from byte 16. */
const device = (...rest: number[]) => {
  const value = new Uint8Array(40)
  value.set(text("out0"))
  value.set(rest, 16)
  return value
}
const ask = (what: string, file: number, request: number, value: Uint8Array) => {
  if (libc.ioctl(file, request, ptr(value)) !== 0) throw new Error(`packets: ${what} was refused`)
}

/** Sets the device and the routes, and calls `seen` with "tcp 203.0.113.9:443" for every packet that leaves. */
export function watch(seen: (packet: string) => void) {
  const tunnel = libc.open(ptr(text("/dev/net/tun")), 0o4002)
  if (tunnel < 0) throw new Error("packets: /dev/net/tun could not be opened")
  const [four, six] = [libc.socket(inet, 2, 0), libc.socket(inet6, 2, 0)]
  ask("the device", tunnel, 0x400454ca, device(0x01, 0x10))
  ask("its address", four, 0x8916, device(inet, 0, 0, 0, 10, 99, 0, 1))
  ask("switching it on", four, 0x8914, device(0x41, 0))
  const number = device()
  ask("its number", four, 0x8933, number)

  const name = text("out0")
  const route = new Uint8Array(120)
  route[8] = route[40] = inet
  route[56] = 1
  new DataView(route.buffer).setBigUint64(88, BigInt(ptr(name)), true)
  ask("the route", four, 0x890b, route)
  // (fd99::1)
  const address = new Uint8Array(24)
  address.set([0xfd, 0x99])
  address.set([1, 128], 15)
  address.set(number.subarray(16, 20), 20)
  ask("its IPv6 address", six, 0x8916, address)
  const route6 = new Uint8Array(80)
  route6[56] = route6[72] = 1
  route6.set(number.subarray(16, 20), 76)
  ask("the IPv6 route", six, 0x890b, route6)

  const bytes = new Uint8Array(65536)
  const view = new DataView(bytes.buffer)
  setInterval(() => {
    while (libc.read(tunnel, ptr(bytes), bytes.length) > 0) {
      const old = bytes[0]! >> 4 === 4
      const protocol = old ? bytes[9]! : bytes[6]!
      // (what the system itself tells its neighbours over IPv6)
      if (!old && (protocol === 0 || protocol === 58)) continue
      const to = old ? bytes.subarray(16, 20).join(".") : `[${Array.from({ length: 8 }, (_, at) => view.getUint16(24 + at * 2).toString(16)).join(":")}]`
      const port = view.getUint16((old ? (bytes[0]! & 15) * 4 : 40) + 2)
      seen(protocol === 6 ? `tcp ${to}:${port}` : protocol === 17 ? `udp ${to}:${port}` : `protocol ${protocol} ${to}`)
    }
  }, 20)
}
