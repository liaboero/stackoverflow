//! Raffinement local posé sur le sol glissant (`refine3d`, `sol_noeud`).
//!
//! `--cas vide` : veine avec sol, sans maquette, grilles fines posées sur le
//! sol. L'écoulement uniforme doit rester uniforme ; écarts maximaux de
//! chaque grille.
//! `--cas demi` : demi-sphère posée sur le sol glissant (plan de symétrie)
//! contre la sphère entière sans sol, mêmes grilles : 2 Cx (demi) = Cx.
//! `--cas entiere` : la sphère entière.
//! Options : --l, --raff (grilles), --re, --t, --sa 0|1, --marge.
use lbm::bodies3d::Body3D;
use lbm::cpu::Ramp;
use lbm::gpu3d::{Gpu3D, RefinePlan};
use lbm::stl::{icosphere, MeshBody, MeshSetup};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: f64| a.iter().position(|s| *s == format!("--{k}")).and_then(|i| a.get(i + 1)?.parse().ok()).unwrap_or(d);
    let cas = a.iter().position(|s| s == "--cas").and_then(|i| a.get(i + 1).cloned()).unwrap_or("vide".into());
    let l = get("l", 16.0) as usize;
    let raff = get("raff", 1.0) as usize;
    let (re, t_end, marge) = (get("re", 100.0), get("t", 20.0), get("marge", 0.8));
    let sa = get("sa", 0.0) != 0.0;
    let u = 0.1f32;
    let tris = icosphere(0.5, [0.0; 3], 4);
    // Centre de la sphère dans le plan du sol (z = −½), ou veine sans sol.
    let setup = MeshSetup { ref_length: Some(1.0), margin: marge, ground: (cas != "entiere" && cas != "vide_sans_sol").then(|| -0.5 - 0.25 / l as f64), ..Default::default() };
    let (mut body, _) = Body3D::from_mesh(&tris, l, &setup).unwrap();
    if cas.starts_with("vide") {
        let m = body.mesh.as_ref().unwrap();
        let loin = m.tris.iter().map(|t| t.map(|p| [p[0], p[1], p[2] + 1e4])).collect();
        body.mesh = Some(std::sync::Arc::new(MeshBody::new(loin, false)));
    }
    let plan = RefinePlan { boxes: [(0.6, 1.5, 0.6), (0.3, 0.6, 0.3), (0.15, 0.3, 0.15)][..raff].to_vec(), ..Default::default() };
    let mut g = Gpu3D::with_plan(&body, u as f64 * l as f64 / re, u, true, sa, &plan).unwrap_or_else(|e| panic!("{e}"));
    for (k, (d, o, s)) in g.grids().iter().enumerate() {
        println!("grille {k} ×{s} {d:?} origine {o:?}");
    }
    let spt = l as f64 / u as f64;
    let ramp = Ramp { steps: (4.0 * spt) as u64, u };
    let q = 0.5 * (u as f64).powi(2) * body.area;
    let n = t_end as usize;
    let (mut cx, mut cz, mut nb) = (0.0, 0.0, 0);
    for k in 0..n {
        g.run(spt.round() as usize, &ramp);
        let f = g.take_forces();
        if k >= n * 2 / 3 {
            cx += f.fx / q;
            cz += f.fz / q;
            nb += 1;
        }
    }
    if cas.starts_with("vide") {
        for k in 0..=raff {
            let gr = g.grid(k);
            let d = [gr.nx, gr.ny, gr.nz];
            let mac = gr.macros();
            let mut e = [(0.0f64, [0usize; 3]); 4];
            for (c, m) in mac.iter().enumerate() {
                let p = [c % d[0], (c / d[0]) % d[1], c / (d[0] * d[1])];
                let v = [(m[0] - u) / u, m[1] / u, m[2] / u, m[3] - 1.0].map(|v| v.abs() as f64);
                for i in 0..4 {
                    if !(v[i] <= e[i].0) {
                        e[i] = (v[i], p);
                    }
                }
            }
            println!("grille {k} : |u−U|/U {:.2e} en {:?} · |v|/U {:.2e} · |w|/U {:.2e} en {:?} · |ρ−1| {:.2e}", e[0].0, e[0].1, e[1].0, e[2].0, e[2].1, e[3].0);
        }
    } else {
        let k = if cas == "demi" { 2.0 } else { 1.0 };
        let s = g.surface_forces().unwrap();
        println!(
            "{cas} raff {raff} : Cx (échange) {:.4} · Cx surface {:.4} · Cz {:.4}",
            k * cx / nb as f64,
            (s.pressure_wall[0] + s.friction[0]) * k / q,
            cz / nb as f64
        );
        // Sillage : u/U derrière la sphère, aux hauteurs 0, ¼, ½, ¾, 1 D.
        let (bb, zc) = (body.bounds, if cas == "demi" { -0.5 } else { 0.5 * (body.bounds.z0 + body.bounds.z1) });
        let (gs, lf) = (g.grids(), l as f64);
        let mac: Vec<_> = (0..gs.len()).map(|k| g.grid(k).macros()).collect();
        for x in [0.25, 0.75, 1.25, 2.0, 3.0] {
            let mut s = String::new();
            for z in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let p = [bb.x1 + x * lf, 0.5 * (bb.y0 + bb.y1), zc + z * lf];
                let v = (0..gs.len()).rev().find_map(|k| {
                    let (d, o, sc) = gs[k];
                    let q = [0, 1, 2].map(|a| (p[a] - o[a]) * sc);
                    let i = q.map(|v| v.floor() as i64);
                    let m = if k == 0 { 0 } else { 2 };
                    if (0..3).any(|a| (i[a] < m && !(a == 2 && cas == "demi")) || i[a].max(0) + 1 + m >= d[a] as i64) {
                        return None;
                    }
                    let mut r = 0.0;
                    for c in 0..8 {
                        let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
                        let w: f64 = (0..3).map(|a| { let f = q[a] - i[a] as f64; if o[a] == 1 { f } else { 1.0 - f } }).product();
                        let j = [0, 1, 2].map(|a| (i[a].max(0) as usize) + o[a]);
                        r += w * mac[k][j[0] + d[0] * (j[1] + d[1] * j[2])][0] as f64;
                    }
                    Some(r / u as f64)
                });
                s += &format!(" {:.4}", v.unwrap_or(f64::NAN));
            }
            println!("  x = {x} D :{s}");
        }
    }
}
