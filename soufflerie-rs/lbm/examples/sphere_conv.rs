//! Convergence en maillage de la traînée d'une sphère à Re = 100 (même
//! géométrie que le test `surfels_sphere_re100`, veine à l'échelle du
//! diamètre) : référence des parois de Bouzidi et des surfels.
//!
//! sphere_conv <L1,L2,…> [surfels 0/1]
//!
//! L : mailles par diamètre. Les variantes des surfels se choisissent par
//! les variables habituelles (`SOUFFLERIE_SURFELS_MIROIR`,
//! `SOUFFLERIE_SURFELS_RECON`).
use lbm::bodies3d::Body3D;
use lbm::cpu::Ramp;
use lbm::gpu3d::Gpu3D;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ls: Vec<usize> = a.get(1).map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or(vec![8, 16]);
    let surf = a.get(2).is_some_and(|v| v == "1");
    let tris = lbm::stl::icosphere(1.0, [0.0; 3], 5);
    for l in ls {
        let u = 0.1f32;
        let nu = u as f64 * l as f64 / 100.0;
        let ramp = Ramp { steps: 4 * l as u64 * 10, u };
        let (mut b, _) = Body3D::from_mesh(&tris, l, &lbm::stl::MeshSetup::default()).unwrap();
        b.surfels = surf;
        let mut g = Gpu3D::new(&b, nu, u, true).expect("GPU");
        let steps = (30.0 * l as f64 / u as f64) as usize;
        let tail = 100 * l;
        g.run(steps - tail, &ramp);
        let _ = g.take_forces();
        g.run(tail, &ramp);
        let f = g.take_forces();
        let q = 0.5 * (u as f64).powi(2) * b.area;
        let bx = g.box_forces(0.5).map_or(f64::NAN, |v| v[0] / q);
        println!("L = {l} surfels {surf} ({} × {} × {}) : Cx échange {:.4}, bilan sur boîte {bx:.4}{}", b.nx, b.ny, b.nz, f.fx / q, if g.lost { " PERDU" } else { "" });
    }
}
