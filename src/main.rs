//! robo shapeflex engine, protocol 1.
//!
//! Does the arithmetic of the free-form deformation for robo shapeflex: for every point of the geometry its weights in the
//! cage (Bezier, linear or Catmull-Rom on each axis) and the sum over the control points that moved. The same formulas as
//! `robo_shapeflex/calc.rb` (which does the job when this program is missing). It stays open while the tool works and answers
//! over a loopback socket (see `main`), so a request costs no program start. Every request is `[cmd u8][len u32][payload]`,
//! every answer `[status u8 (0 ok, 1 error)][len u32][payload]`, little-endian.
//!
//!   V            -> protocol u32
//!   C cage       origin 3 f64, axes 9 f64 (three unit vectors), sizes 3 f64, counts 3 u32, interp u8 (0 Bezier, 1 linear, 2 Catmull-Rom)
//!   P points     set u8 (0 or 1), matrix 16 f64 (column-major, local -> world, as SketchUp's Transformation#to_a), n u32, n * 3 f64
//!                (local points). The set is kept: D can be asked again and again (the live preview).
//!   D deform     set u8, k u32, k * (i u32, j u32, k u32, dx f64, dy f64, dz f64) the control points that moved (world vectors)
//!                -> m u32, m * index u32, m * 3 f64: the points that moved (more than 1e-9) and how far, as LOCAL vectors
//!                (so they go straight to Entities#transform_by_vectors)
//!   Q            quit

#![windows_subsystem = "windows"]

use std::io::{self, BufReader, BufWriter, Read, Write};

const PROTOCOL: u32 = 1;
const MAX_COUNT: usize = 8;
const MIN_MOVE: f64 = 1.0e-9;

type V3 = [f64; 3];

#[derive(Clone)]
struct Cage {
    origin: V3,
    axes: [V3; 3],
    sizes: V3,
    counts: [usize; 3],
    interp: u8,
}

struct Set {
    world: Vec<V3>,
    /// the inverse of the 3 x 3 part of the matrix, rows: a world vector -> a local vector
    inverse: [[f64; 3]; 3],
}

struct State {
    cage: Option<Cage>,
    sets: [Option<Set>; 2],
}

fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

/// n over k, as a float.
fn binomial(n: usize, k: usize) -> f64 {
    let mut r = 1.0;
    for i in 1..=k { r = r * (n - k + i) as f64 / i as f64; }
    r
}

/// The weight of each control point of one axis (`count` points) for the parameter t (0 to 1).
fn weights(count: usize, t: f64, interp: u8, w: &mut [f64; MAX_COUNT]) {
    for x in w.iter_mut() { *x = 0.0; }
    let n = count - 1;
    match interp {
        1 | 2 => {
            let pos = t * n as f64;
            let seg = (pos.floor().max(0.0) as usize).min(n - 1);
            let u = pos - seg as f64;
            if interp == 1 {
                w[seg] = 1.0 - u;
                w[seg + 1] = u;
            } else {
                let (u2, u3) = (u * u, u * u * u);
                let parts = [-0.5 * u3 + u2 - 0.5 * u, 1.5 * u3 - 2.5 * u2 + 1.0, -1.5 * u3 + 2.0 * u2 + 0.5 * u, 0.5 * u3 - 0.5 * u2];
                for (k, weight) in parts.iter().enumerate() {
                    let i = seg as i64 - 1 + k as i64;
                    if i < 0 {
                        w[0] += 2.0 * weight;
                        w[1] -= weight;
                    } else if i > n as i64 {
                        w[n] += 2.0 * weight;
                        w[n - 1] -= weight;
                    } else {
                        w[i as usize] += weight;
                    }
                }
            }
        }
        _ => {
            for i in 0..=n { w[i] = binomial(n, i) * t.powi(i as i32) * (1.0 - t).powi((n - i) as i32); }
        }
    }
}

/// How far the world point `p` moves when the control points move by `moved` ([i, j, k, dx, dy, dz]).
fn displace(cage: &Cage, p: V3, moved: &[(usize, usize, usize, V3)]) -> V3 {
    let rel = [p[0] - cage.origin[0], p[1] - cage.origin[1], p[2] - cage.origin[2]];
    let mut w = [[0.0f64; MAX_COUNT]; 3];
    for a in 0..3 {
        let t = (dot(rel, cage.axes[a]) / cage.sizes[a]).clamp(0.0, 1.0);
        weights(cage.counts[a], t, cage.interp, &mut w[a]);
    }
    let mut d = [0.0; 3];
    for &(i, j, k, v) in moved {
        let x = w[0][i] * w[1][j] * w[2][k];
        if x == 0.0 { continue; }
        d[0] += x * v[0];
        d[1] += x * v[1];
        d[2] += x * v[2];
    }
    d
}

fn inverse3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = [
        [m[1][1] * m[2][2] - m[1][2] * m[2][1], m[0][2] * m[2][1] - m[0][1] * m[2][2], m[0][1] * m[1][2] - m[0][2] * m[1][1]],
        [m[1][2] * m[2][0] - m[1][0] * m[2][2], m[0][0] * m[2][2] - m[0][2] * m[2][0], m[0][2] * m[1][0] - m[0][0] * m[1][2]],
        [m[1][0] * m[2][1] - m[1][1] * m[2][0], m[0][1] * m[2][0] - m[0][0] * m[2][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]],
    ];
    let det = m[0][0] * c[0][0] + m[0][1] * c[1][0] + m[0][2] * c[2][0];
    if det.abs() < 1e-18 { return None; }
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { r[i][j] = c[i][j] / det; } }
    Some(r)
}

struct Reader<'a> { data: &'a [u8], at: usize }

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.at + n > self.data.len() { return Err("short request".to_string()); }
        let s = &self.data[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64, String> { Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn v3(&mut self) -> Result<V3, String> { Ok([self.f64()?, self.f64()?, self.f64()?]) }
}

fn handle(st: &mut State, cmd: u8, payload: &[u8], out: &mut Vec<u8>) -> Result<bool, String> {
    let mut r = Reader { data: payload, at: 0 };
    match cmd {
        b'V' => out.extend_from_slice(&PROTOCOL.to_le_bytes()),
        b'C' => {
            let origin = r.v3()?;
            let axes = [r.v3()?, r.v3()?, r.v3()?];
            let sizes = r.v3()?;
            let counts = [r.u32()? as usize, r.u32()? as usize, r.u32()? as usize];
            let interp = r.u8()?;
            if counts.iter().any(|&c| c < 2 || c > MAX_COUNT) { return Err("counts".to_string()); }
            if sizes.iter().any(|&s| !(s > 0.0)) { return Err("sizes".to_string()); }
            st.cage = Some(Cage { origin, axes, sizes, counts, interp });
        }
        b'P' => {
            let id = r.u8()? as usize;
            if id > 1 { return Err("set".to_string()); }
            let mut m = [0.0; 16];
            for x in m.iter_mut() { *x = r.f64()?; }
            let n = r.u32()? as usize;
            if n.checked_mul(24).map_or(true, |b| b > payload.len()) { return Err("short request".to_string()); }
            // world = L * local + t, L from the columns of the matrix
            let l = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]];
            let inverse = inverse3(l).ok_or_else(|| "matrix".to_string())?;
            let mut world = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.v3()?;
                world.push([
                    l[0][0] * p[0] + l[0][1] * p[1] + l[0][2] * p[2] + m[12],
                    l[1][0] * p[0] + l[1][1] * p[1] + l[1][2] * p[2] + m[13],
                    l[2][0] * p[0] + l[2][1] * p[1] + l[2][2] * p[2] + m[14],
                ]);
            }
            st.sets[id] = Some(Set { world, inverse });
        }
        b'D' => {
            let id = r.u8()? as usize;
            if id > 1 { return Err("set".to_string()); }
            let k = r.u32()? as usize;
            let cage = st.cage.clone().ok_or_else(|| "no cage".to_string())?;
            let set = st.sets[id].as_ref().ok_or_else(|| "no points".to_string())?;
            let mut moved = Vec::with_capacity(k);
            for _ in 0..k {
                let (i, j, kk) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
                if i >= cage.counts[0] || j >= cage.counts[1] || kk >= cage.counts[2] { return Err("index".to_string()); }
                moved.push((i, j, kk, r.v3()?));
            }
            let n = set.world.len();
            let threads = if n < 4096 { 1 } else { std::thread::available_parallelism().map_or(1, |v| v.get()).min(16) };
            let chunk = (n + threads - 1) / threads.max(1);
            let found: Vec<Vec<(u32, V3)>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads).map(|t| {
                    let (cage, moved, set) = (&cage, &moved, set);
                    s.spawn(move || {
                        let mut list = Vec::new();
                        let (from, to) = (t * chunk, ((t + 1) * chunk).min(n));
                        for idx in from..to {
                            let d = displace(cage, set.world[idx], moved);
                            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() < MIN_MOVE { continue; }
                            let inv = &set.inverse;
                            list.push((idx as u32, [dot(inv[0], d), dot(inv[1], d), dot(inv[2], d)]));
                        }
                        list
                    })
                }).collect();
                handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            let total: usize = found.iter().map(|l| l.len()).sum();
            out.extend_from_slice(&(total as u32).to_le_bytes());
            for l in &found { for (idx, _) in l { out.extend_from_slice(&idx.to_le_bytes()); } }
            for l in &found { for (_, d) in l { for x in d { out.extend_from_slice(&x.to_le_bytes()); } } }
        }
        b'Q' => return Ok(false),
        _ => return Err("unknown request".to_string()),
    }
    Ok(true)
}

/// The requests and answers over one connection, until it closes or Q comes.
fn serve<R: Read, W: Write>(mut inp: R, mut outp: W) {
    let mut st = State { cage: None, sets: [None, None] };
    loop {
        let mut head = [0u8; 5];
        if inp.read_exact(&mut head).is_err() { break; }
        let n = u32::from_le_bytes([head[1], head[2], head[3], head[4]]) as usize;
        let mut payload = vec![0u8; n];
        if inp.read_exact(&mut payload).is_err() { break; }
        let mut out = Vec::new();
        let (status, go) = match handle(&mut st, head[0], &payload, &mut out) {
            Ok(go) => (0u8, go),
            Err(e) => {
                out = e.into_bytes();
                (1u8, true)
            }
        };
        let _ = outp.write_all(&[status]);
        let _ = outp.write_all(&(out.len() as u32).to_le_bytes());
        let _ = outp.write_all(&out);
        if outp.flush().is_err() || !go { break; }
    }
}

/// `--port-file <file> --token <text>`: SketchUp starts the engine with no standard input or output at all; the engine
/// listens on the loopback only (127.0.0.1, a free port), writes the port into the file and serves the one connection
/// that first sends the token (a random text made by robo shapeflex for this start). Without arguments: standard input and
/// output (tests).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let (Some(file), Some(token)) = (arg("--port-file"), arg("--token")) {
        let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
            Ok(l) => l,
            Err(_) => return,
        };
        let port = match listener.local_addr() {
            Ok(a) => a.port(),
            Err(_) => return,
        };
        let tmp = format!("{}.part", file);
        if std::fs::write(&tmp, port.to_string()).is_err() || std::fs::rename(&tmp, &file).is_err() { return; }
        for _attempt in 0..4 {
            let (stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => return,
            };
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(20)));
            let mut first = vec![0u8; token.len()];
            let mut r = &stream;
            if r.read_exact(&mut first).is_err() || first != token.as_bytes() { continue; }
            let _ = stream.set_read_timeout(None);
            let reader = match stream.try_clone() {
                Ok(s) => s,
                Err(_) => return,
            };
            serve(BufReader::with_capacity(1 << 20, reader), BufWriter::with_capacity(1 << 20, stream));
            return;
        }
        return;
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve(BufReader::with_capacity(1 << 20, stdin.lock()), BufWriter::with_capacity(1 << 20, stdout.lock()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cage(interp: u8) -> Cage {
        Cage { origin: [0.0; 3], axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], sizes: [10.0, 20.0, 30.0], counts: [3, 4, 5], interp }
    }

    #[test]
    fn weights_add_up_to_one_and_keep_a_line() {
        for interp in 0..3u8 {
            for count in 2..=8usize {
                for &t in &[0.0, 0.17, 0.5, 0.83, 1.0] {
                    let mut w = [0.0; MAX_COUNT];
                    weights(count, t, interp, &mut w);
                    let sum: f64 = w[..count].iter().sum();
                    let mean: f64 = w[..count].iter().enumerate().map(|(i, x)| i as f64 * x).sum();
                    assert!((sum - 1.0).abs() < 1e-12, "sum {} {} {}", interp, count, t);
                    assert!((mean - t * (count - 1) as f64).abs() < 1e-12, "line {} {} {}", interp, count, t);
                }
            }
        }
    }

    #[test]
    fn a_moved_handle_takes_its_own_point_with_it_in_catmull_rom() {
        let c = cage(2);
        let d = displace(&c, [5.0, 10.0, 15.0], &[(1, 1, 2, [0.0, 0.0, 4.0])]);
        // the point (5, 10, 15) is not the place of the handle (1, 1, 2): that one is (5, 6.67, 15)
        let on = displace(&c, [5.0, 20.0 / 3.0, 15.0], &[(1, 1, 2, [0.0, 0.0, 4.0])]);
        assert!((on[2] - 4.0).abs() < 1e-9);
        assert!(d[2] < 4.0);
    }

    #[test]
    fn the_whole_conversation() {
        let mut st = State { cage: None, sets: [None, None] };
        let mut out = Vec::new();
        let mut c = Vec::new();
        for v in [0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 20.0, 30.0] { c.extend_from_slice(&v.to_le_bytes()); }
        for v in [3u32, 4, 5] { c.extend_from_slice(&v.to_le_bytes()); }
        c.push(0);
        handle(&mut st, b'C', &c, &mut out).unwrap();
        let mut p = vec![0u8];
        let m = [2.0f64, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]; // scale 2 about the origin
        for v in m { p.extend_from_slice(&v.to_le_bytes()); }
        p.extend_from_slice(&1u32.to_le_bytes());
        for v in [2.5f64, 5.0, 7.5] { p.extend_from_slice(&v.to_le_bytes()); } // world (5, 10, 15): the middle of the cage
        handle(&mut st, b'P', &p, &mut out).unwrap();
        let mut d = vec![0u8];
        d.extend_from_slice(&1u32.to_le_bytes());
        for v in [1u32, 1, 2] { d.extend_from_slice(&v.to_le_bytes()); }
        for v in [0.0f64, 0.0, 4.0] { d.extend_from_slice(&v.to_le_bytes()); }
        out.clear();
        handle(&mut st, b'D', &d, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 1);
        let z = f64::from_le_bytes(out[24..32].try_into().unwrap());
        assert!(z > 0.0 && z < 2.0 + 1e-9); // a world move of at most 4, half of it in the local units
    }
}
