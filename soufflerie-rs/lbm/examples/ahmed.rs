//! Validation automobile : corps d'Ahmed (lunette 25° ou 35°) sur sol mobile.
//!
//! Géométrie : `bodies3d::ahmed_tris` (1044 × 389 × 288 mm, avant en congés
//! de 100 mm, garde au sol 50 mm, quatre pieds de 30 mm). Référence de
//! longueur : la longueur de la maquette ; de surface : 389 × 288 mm.
//! Mesures :
//! - Cx par bilan de quantité de mouvement sur des boîtes autour de la
//!   maquette (moyenne des flux instantanés), face inférieure à mi-hauteur
//!   de la garde au sol : elle coupe les pieds, dont la partie haute reste
//!   dans la boîte (retirée ensuite, Ahmed corrige sa traînée de celle des
//!   pieds) ;
//! - Cx intégré sur la surface (`Gpu3D::surface_forces`), séparé comme chez
//!   Ahmed en pression sur l'avant (x < 100 mm, C_K), la lunette (C_S), le
//!   culot (C_B) et le reste (C_R = Cx − C_K − C_S − C_B, frottement surtout) ;
//! - profils de vitesse U, W dans le plan de symétrie, aux points mesurés
//!   par Lienhart et Schenk (fichiers `validation/ahmed/lienhart_*_y0.csv`).
//!
//! `cargo run --release --example ahmed -- --phi 25 --l 64` (léger) ;
//! options : --marge (veine, 0,5), --t (durée, t* = L/U), --moy (fenêtre de
//! moyenne), --re (2,78e6), --pieds 0|1, --plancher 0|1 (plancher fixe sous
//! loi de paroi), --memoire (Go, plafond), --sortie ; --boites
//! "amont,aval,côté;…" : grilles fines imbriquées (×2, ×4…) autour de la
//! maquette, posées sur le sol, emprises en longueurs de maquette ; les
//! relevés (surface, boîtes, profils) viennent de la plus fine qui couvre
//! chaque point ; --dx, --dy (mailles) : décalage de la maquette en x, en y ;
//! --dlarg (mm) : flancs écartés d'autant de chaque côté, --dhaut (mm) : toit,
//! lunette et arêtes relevés d'autant (bandes planes étirées, congés et angle
//! de lunette inchangés, surface de référence réelle). Ces trois options ne
//! servent qu'à placer une face entre deux nœuds (distance q affichée).
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use lbm::bodies3d::{ahmed, ahmed_tris, Body3D};
use lbm::cpu::Ramp;
use lbm::gpu3d::{Gpu3D, RefinePlan};
use lbm::stl::{MeshSetup, Unit};

struct Args(Vec<String>);

impl Args {
    fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> T {
        let key = format!("--{k}");
        self.0.iter().position(|a| *a == key).and_then(|i| self.0.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
}

/// Flux sortant ∮ (ρ u u·n + p n) dA sur la boîte [lo, hi] (nœuds), nœuds
/// solides exclus (la face coupe les pieds) ; force sur la maquette = −flux.
fn box_flux(mac: &[[f32; 4]], solid: &dyn Fn(usize, usize, usize) -> bool, d: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> [f64; 4] {
    let mut flux = [0.0f64; 4];
    for (ax, sgn, pos) in [(0, -1.0, lo[0]), (0, 1.0, hi[0]), (1, -1.0, lo[1]), (1, 1.0, hi[1]), (2, -1.0, lo[2]), (2, 1.0, hi[2])] {
        let (a1, a2) = ((ax + 1) % 3, (ax + 2) % 3);
        for i in lo[a1]..=hi[a1] {
            for j in lo[a2]..=hi[a2] {
                let w = (if i == lo[a1] || i == hi[a1] { 0.5 } else { 1.0 }) * (if j == lo[a2] || j == hi[a2] { 0.5 } else { 1.0 });
                let mut p = [0usize; 3];
                p[ax] = pos;
                p[a1] = i;
                p[a2] = j;
                if solid(p[0], p[1], p[2]) {
                    continue;
                }
                let c = mac[p[0] + d[0] * (p[1] + d[1] * p[2])];
                let (u, rho) = ([c[0] as f64, c[1] as f64, c[2] as f64], c[3] as f64);
                let un = sgn * u[ax];
                flux[3] += w * rho * un;
                for k in 0..3 {
                    flux[k] += w * (rho * u[k] * un + if k == ax { sgn * (rho - 1.0) / 3.0 } else { 0.0 });
                }
            }
        }
    }
    flux
}

/// Traction visqueuse et turbulente modélisée ∮ 2 ρ ν_e S·n dA sur la même
/// boîte (composante x), par face : différences centrées, ν_t = ν̃.
fn box_visc(mac: &[[f32; 4]], nut: &[f32], nu: f64, solid: &dyn Fn(usize, usize, usize) -> bool, d: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for (m, (ax, sgn, pos)) in [(0, -1.0, lo[0]), (0, 1.0, hi[0]), (1, -1.0, lo[1]), (1, 1.0, hi[1]), (2, -1.0, lo[2]), (2, 1.0, hi[2])].into_iter().enumerate() {
        let (a1, a2) = ((ax + 1) % 3, (ax + 2) % 3);
        for i in lo[a1]..=hi[a1] {
            for j in lo[a2]..=hi[a2] {
                let mut p = [0usize; 3];
                p[ax] = pos;
                p[a1] = i;
                p[a2] = j;
                let der = |a: usize, k: usize| -> Option<f64> {
                    let (mut q0, mut q1) = (p, p);
                    q0[a] = p[a].checked_sub(1)?;
                    q1[a] += 1;
                    if solid(q0[0], q0[1], q0[2]) || solid(q1[0], q1[1], q1[2]) {
                        return None;
                    }
                    let c = |q: [usize; 3]| mac[q[0] + d[0] * (q[1] + d[1] * q[2])][k] as f64;
                    Some(0.5 * (c(q1) - c(q0)))
                };
                if solid(p[0], p[1], p[2]) {
                    continue;
                }
                let (Some(g1), Some(g2)) = (der(ax, 0), der(0, ax)) else { continue };
                out[m] += sgn * (nu + nut[p[0] + d[0] * (p[1] + d[1] * p[2])] as f64) * (g1 + g2);
            }
        }
    }
    out
}

/// Parts de la traînée (unités du réseau), sommées sur un relevé de surface.
#[derive(Default, Clone, Copy)]
struct Parts {
    /// Pression : avant, lunette, culot, autres faces.
    k: f64,
    s: f64,
    b: f64,
    autres: f64,
    /// Frottement de la caisse.
    frott: f64,
    /// Pieds : total, et partie au-dessus de la face basse des boîtes.
    pieds: f64,
    pieds_haut: [f64; 3],
    /// Cp maximal sur l'avant (point d'arrêt), sommé sur les relevés.
    cp_arret: f64,
}

fn main() {
    let a = Args(std::env::args().collect());
    let phi: f64 = a.get("phi", 25.0);
    let l: usize = a.get("l", 64);
    let marge: f64 = a.get("marge", 0.5);
    let t_end: f64 = a.get("t", 12.0);
    let moy: f64 = a.get("moy", 4.0);
    let re: f64 = a.get("re", 2.78e6);
    let pieds = a.get("pieds", 1u32) == 1;
    let mem_max: f64 = a.get("memoire", 6.5);
    let sortie: String = a.get("sortie", "target/ahmed".to_string());
    // Variantes de diagnostic de la loi de paroi (`Gpu3D::set_essai`).
    let essai: u32 = a.get("essai", 0);
    let u = 0.1f32;
    // Bilan détaillé (--bilan 1) : masse absorbée par la paroi, contrainte
    // visqueuse des faces, échange et surface par tranche de x.
    let bilan = a.get("bilan", 0u32) == 1;
    std::fs::create_dir_all(&sortie).unwrap();

    // Maquette : mm par maille, facettes d'au plus deux mailles (la surface
    // est relevée maille par maille dans chaque facette).
    let h = ahmed::LONGUEUR / l as f64;
    let ds = (2.0 * h).min(10.0);
    let depth = h;
    let mut tris = ahmed_tris(phi, pieds, ds, depth);
    let (dlarg, dhaut): (f64, f64) = (a.get("dlarg", 0.0), a.get("dhaut", 0.0));
    let cy = 0.5 * ahmed::LARGEUR - ahmed::RAYON;
    for p in tris.iter_mut().flatten() {
        p[1] += dlarg * (p[1] / cy).clamp(-1.0, 1.0);
        p[2] += dhaut * ((p[2] - ahmed::RAYON) / (ahmed::HAUTEUR - 2.0 * ahmed::RAYON)).clamp(0.0, 1.0);
    }
    let (largeur, hauteur) = (ahmed::LARGEUR + 2.0 * dlarg, ahmed::HAUTEUR + dhaut);
    lbm::stl::write_stl(std::path::Path::new(&format!("{sortie}/ahmed_{phi}.stl")), &tris).unwrap();
    // Garde : le bas de la boîte englobante (bas des pieds, à −50 − depth mm)
    // est posé à `ground` + ¼ de maille au-dessus du plancher (z = −½) ; la
    // caisse est alors exactement à 50 mm du plancher.
    let setup = MeshSetup {
        unit: Unit::Mm,
        ref_length: Some(ahmed::LONGUEUR),
        ref_area: Some(largeur * hauteur),
        margin: marge,
        ground: Some(if pieds { -depth - 0.25 * h } else { ahmed::GARDE - 0.25 * h }),
        // Décalage de la maquette en x (mailles de la veine) : dispersion de
        // placement (le culot est sinon à 0,7 maille après un nœud).
        offset: [a.get("dx", 0.0), a.get("dy", 0.0), 0.0],
        ..Default::default()
    };
    let (body, info) = Body3D::from_mesh(&tris, l, &setup).unwrap_or_else(|e| panic!("maquette : {e}"));
    let n = body.nx * body.ny * body.nz;
    // Grilles fines posées sur le sol.
    let fines: String = a.get("boites", String::new());
    let plan = RefinePlan {
        boxes: fines
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                let v: Vec<f64> = s.split(',').map(|x| x.trim().parse().expect("--boites amont,aval,côté;…")).collect();
                (v[0], v[1], v[2])
            })
            .collect(),
        ..Default::default()
    };
    let mem = n as f64 * (lbm::gpu3d::bytes_per_cell(true) + 32) as f64 / 1e9;
    println!(
        "Ahmed {phi}° · L = {l} mailles (h = {h:.2} mm) · veine {}×{}×{} = {:.1} M mailles ≈ {mem:.1} Go · blocage {:.1} % · {} triangles{}",
        body.nx,
        body.ny,
        body.nz,
        n as f64 / 1e6,
        100.0 * info.blockage,
        tris.len(),
        if info.diag.watertight() { "" } else { " (maillage ouvert !)" }
    );
    if mem > mem_max {
        eprintln!("Mémoire estimée {mem:.1} Go > --memoire {mem_max} : réduire L ou la marge.");
        std::process::exit(1);
    }
    let nu = u as f64 * l as f64 / re;
    // Paroi volumique par surfels (SOUFFLERIE_SURFELS=1) au lieu du rebond de Bouzidi.
    let mut body = body;
    body.surfels = std::env::var("SOUFFLERIE_SURFELS").is_ok_and(|v| v == "1");
    // Plancher fixe sous loi de paroi (--plancher 1), comme la planche de sol
    // de l'essai, au lieu du sol glissant (tapis idéal).
    body.plancher_fixe = a.get("plancher", 0u32) == 1;
    if body.plancher_fixe {
        println!("  plancher fixe sous loi de paroi (l'échange de quantité de mouvement le compte)");
    }
    let mut sim = Gpu3D::with_plan(&body, nu, u, a.get("fp16", 1u32) == 1, lbm::gpu3d::Turbulence::rans_from_env(), &plan).unwrap_or_else(|e| panic!("GPU : {e}"));
    if essai != 0 {
        sim.set_essai(essai, 0.0);
    }
    // Loi de paroi hors équilibre (TBLE) : SOUFFLERIE_TBLE=eq|gp|gpc.
    if let Some(m) = lbm::tble::ParoiTble::from_env() {
        sim.set_paroi_tble(Some(m));
        println!("  loi de paroi : {}", m.nom());
    }
    println!("{} · τ₀ = {:.6} · liens de paroi {}", sim.adapter_name(), sim.tau0, sim.wall_count);
    // Grilles : dimensions, origine (mailles de la veine), rapport.
    let gs = sim.grids();
    let solides: Vec<Vec<bool>> = (0..gs.len())
        .map(|k| {
            let g = sim.grid(k);
            (0..g.nx * g.ny * g.nz).map(|c| g.is_solid(c % g.nx, (c / g.nx) % g.ny, c / (g.nx * g.ny))).collect()
        })
        .collect();
    let mailles: usize = gs.iter().map(|g| g.0.iter().product::<usize>()).sum();
    // Mises à jour de maille par pas de la veine.
    let cout: f64 = gs.iter().map(|g| g.0.iter().product::<usize>() as f64 * g.2).sum();
    for (k, (dg, o, s)) in gs.iter().enumerate().skip(1) {
        println!(
            "  grille fine {k} (×{s}, L = {}) : {}×{}×{} = {:.1} M mailles, x {:.1}..{:.1}, z dès {:.2}",
            l as f64 * s,
            dg[0],
            dg[1],
            dg[2],
            dg.iter().product::<usize>() as f64 / 1e6,
            o[0],
            o[0] + (dg[0] - 1) as f64 / s,
            o[2]
        );
    }
    if gs.len() > 1 {
        println!("  {:.1} M mailles en tout, {:.1} M mises à jour par pas de la veine", mailles as f64 / 1e6, cout / 1e6);
    }
    let spt = l as f64 / u as f64;
    let ramp = Ramp { steps: (4.0 * spt) as u64, u };
    let q = 0.5 * (u as f64).powi(2) * body.area;
    let d = [sim.nx, sim.ny, sim.nz];

    // Repère de la maquette (mm) depuis le réseau : x depuis l'avant, y depuis
    // le plan de symétrie, z depuis le dessous de la caisse.
    let bb = body.bounds;
    let ymid = 0.5 * (bb.y0 + bb.y1);
    let z_caisse = if pieds { bb.z0 + (ahmed::GARDE + depth) / h } else { bb.z0 };
    let to_mm = |p: [f64; 3]| [(p[0] - bb.x0) * h, (p[1] - ymid) * h, (p[2] - z_caisse) * h];
    let xs = ahmed::LONGUEUR - ahmed::LUNETTE * phi.to_radians().cos();
    println!(
        "Arête du toit (réseau) : x = {:.2}, z = {:.2} ; culot x = {:.2}",
        bb.x0 + xs / h,
        z_caisse + hauteur / h,
        bb.x0 + ahmed::LONGUEUR / h
    );
    {
        // Distance de chaque face plane au premier nœud fluide, en mailles de
        // la grille la plus fine.
        let (_, o, s) = gs[gs.len() - 1];
        let q = |v: f64, a: usize, sg: f64| {
            let t = sg * (v - o[a]) * s;
            (t + 1e-9).floor() + 1.0 - t
        };
        println!(
            "Premier nœud fluide (mailles fines) : flancs {:.3} {:.3} · toit {:.3} · dessous {:.3} · culot {:.3}",
            q(bb.y0, 1, -1.0),
            q(bb.y1, 1, 1.0),
            q(z_caisse + hauteur / h, 2, 1.0),
            q(z_caisse, 2, -1.0),
            q(bb.x0 + ahmed::LONGUEUR / h, 0, 1.0)
        );
    }
    // Tranches : nez, partie droite jusqu'à 2 mailles de l'arête de toit, 4
    // mailles autour d'elle, lunette et flancs, 2 dernières mailles, culot.
    let hfin = 2.0 / gs[gs.len() - 1].2;
    let (x_nez, x_toit, x_culot) = (bb.x0 + ahmed::RAYON / h, bb.x0 + xs / h, bb.x0 + ahmed::LONGUEUR / h);
    let tranche = move |x: f64| -> usize {
        [x_nez, x_toit - hfin, x_toit + hfin, x_culot - hfin, x_culot - 1e-3].iter().position(|&v| x < v).unwrap_or(5)
    };
    // Aire de chaque triangle placé, retrouvé par son centre.
    // (arrondi : les centres relevés sur une grille fine en reviennent).
    let key = |c: [f64; 3]| c.map(|v| (v * 1e5).round() as i64);
    let mut aire: HashMap<[i64; 3], f64> = HashMap::new();
    for t in &body.mesh.as_ref().unwrap().tris {
        let c = [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0);
        let e1 = [0, 1, 2].map(|k| t[1][k] - t[0][k]);
        let e2 = [0, 1, 2].map(|k| t[2][k] - t[0][k]);
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        aire.insert(key(c), 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt());
    }
    // Boîtes : marges en longueurs de maquette ; face basse à mi-garde.
    let marges = [0.1, 0.2, 0.3];
    let lf = l as f64;
    // Grille du bilan (la plus fine qui contient la boîte, hors recouvrement)
    // et coins, en nœuds de cette grille.
    let boites: Vec<Option<(usize, [usize; 3], [usize; 3])>> = marges
        .iter()
        .map(|&m| {
            (0..gs.len()).rev().find_map(|k| {
                let (dg, o, s) = gs[k];
                let z_cut = ((z_caisse - 0.5 * ahmed::GARDE / h - o[2]) * s).round() / s + o[2];
                let lo = [bb.x0 - m * lf, bb.y0 - m * lf, z_cut];
                let hi = [bb.x1 + m * lf, bb.y1 + m * lf, bb.z1 + m * lf];
                let lo = [0, 1, 2].map(|a| (lo[a] - o[a]) * s);
                let hi = [0, 1, 2].map(|a| (hi[a] - o[a]) * s);
                let b = if k == 0 { 3.0 } else { 6.0 };
                let ok = (0..3).all(|a| lo[a] >= (if a == 2 { 1.0 } else { b }) && hi[a] <= dg[a] as f64 - 1.0 - b);
                ok.then(|| (k, lo.map(|v| (v + 1e-6).floor() as usize), hi.map(|v| v.ceil() as usize)))
            })
        })
        .collect();
    // Face basse de chaque boîte (mm, depuis le dessous de la caisse).
    let z_cut_mm: Vec<f64> = boites.iter().map(|b| b.map_or(f64::INFINITY, |(k, lo, _)| (gs[k].1[2] + lo[2] as f64 / gs[k].2 - z_caisse) * h)).collect();

    let t0 = Instant::now();
    let chunk = (0.25 * spt).round() as usize;
    let total = (t_end * spt).round() as usize;
    // Début de la moyenne calé sur un multiple des lots de pas.
    let debut = ((t_end - moy) * spt / chunk as f64).round() as usize * chunk;
    let mut step = 0usize;
    let mut somme: Vec<Vec<[f32; 4]>> = Vec::new();
    let mut nsnap = 0usize;
    let mut histo: Vec<f64> = Vec::new();
    let mut boite_acc = vec![[0.0f64; 4]; marges.len()];
    let mut visc_acc = [0.0f64; 6];
    // Boîtes témoins, sans maquette : celle de ±0,1 L décalée en x.
    let mut temoins = [[0.0f64; 4]; 2];
    let mut parts = Parts::default();
    // Tranches de x (mailles depuis le nez) : surface, pression et frottement.
    let mut tranches = [[0.0f64; 2]; 7];
    let mut nsurf = 0usize;
    let mut manque = 0.0;
    let mut pref_acc = 0.0;
    let mut next_print = spt;
    while step < total {
        if step == debut {
            let _ = sim.take_forces();
        }
        sim.run(chunk, &ramp);
        step += chunk;
        if step as f64 >= next_print {
            next_print += spt;
            let el = t0.elapsed().as_secs_f64();
            println!(
                "t* = {:.1} · {:.0} s · {:.0} M mailles/s",
                step as f64 / spt,
                el,
                step as f64 * cout / el / 1e6
            );
        }
        // Relevés tous les ½ t* pendant la fenêtre de moyenne.
        if step > debut && (step - debut) % (2 * chunk) == 0 {
            let mac = sim.macros();
            if !mac[n / 2][3].is_finite() {
                eprintln!("Calcul divergé à t* = {:.1}", step as f64 / spt);
                std::process::exit(2);
            }
            if somme.is_empty() {
                somme = gs.iter().map(|g| vec![[0.0; 4]; g.0.iter().product()]).collect();
            }
            for (kg, (dg, _, sg)) in gs.iter().enumerate() {
                let fin;
                let mg: &[[f32; 4]] = if kg == 0 {
                    &mac
                } else {
                    fin = sim.grid(kg).macros();
                    &fin
                };
                for (s, m) in somme[kg].iter_mut().zip(mg) {
                    for k in 0..4 {
                        s[k] += m[k];
                    }
                }
                let solid = |x: usize, y: usize, z: usize| solides[kg][x + dg[0] * (y + dg[1] * z)];
                for (i, b) in boites.iter().enumerate() {
                    if let Some((kb, lo, hi)) = b {
                        if *kb == kg {
                            let f = box_flux(mg, &solid, *dg, *lo, *hi);
                            for k in 0..4 {
                                boite_acc[i][k] -= f[k] / (sg * sg);
                            }
                            if i == 0 && bilan {
                                let dx = (1.3 * lf * sg).round() as usize;
                                for (t, (l0, h0)) in [(lo[0].checked_sub(dx), hi[0].checked_sub(dx)), (Some(lo[0] + dx), Some(hi[0] + dx))].into_iter().enumerate() {
                                    let (Some(l0), Some(h0)) = (l0, h0) else { continue };
                                    if h0 < dg[0] * 17 / 20 {
                                        let f = box_flux(mg, &solid, *dg, [l0, lo[1], lo[2]], [h0, hi[1], hi[2]]);
                                        for k in 0..4 {
                                            temoins[t][k] -= f[k] / (sg * sg);
                                        }
                                    }
                                }
                                let g = sim.grid(kg);
                                let v = box_visc(mg, &g.nu_tilde(), nu * sg, &solid, *dg, *lo, *hi);
                                for k in 0..6 {
                                    visc_acc[k] += v[k] / (sg * sg);
                                }
                            }
                            if i == 0 {
                                // Histoire de la boîte ±0,1 L (pieds compris).
                                histo.push(-f[0] / (sg * sg) / q);
                            }
                        }
                    }
                }
            }
            nsnap += 1;
            // Pression de référence p∞ : moyenne sur la section de veine à
            // mi-chemin entre l'entrée et l'avant (la pression de la veine
            // n'est pas fixée : seule l'entrée impose ρ = 1 aux populations
            // entrantes). Une pression uniforme ne change pas Cx, mais bien
            // sa répartition entre l'avant, la lunette et le culot.
            let xp = (0.5 * bb.x0).round() as usize;
            let (mut ps, mut pn) = (0.0f64, 0usize);
            for z in 0..d[2] {
                for y in 0..d[1] {
                    let m = mac[xp + d[0] * (y + d[1] * z)];
                    ps += (m[3] as f64 - 1.0) / 3.0;
                    pn += 1;
                }
            }
            let pref = ps / pn as f64;
            pref_acc += pref;
            drop(mac);
            if let Some(sf) = sim.surface_forces() {
                let mut cpmax = f64::MIN;
                manque += sf.missed;
                nsurf += 1;
                for ((c, f), (nrm, pw)) in sf.loads.iter().zip(&sf.walls) {
                    let k0 = key(*c);
                    // Case voisine si l'arrondi a basculé.
                    let ar = (0..27)
                        .find_map(|j| aire.get(&[k0[0] + [0, 1, -1][j % 3], k0[1] + [0, 1, -1][j / 3 % 3], k0[2] + [0, 1, -1][j / 9]]))
                        .copied()
                        .expect("triangle relevé inconnu");
                    let fp = -(pw - pref) * nrm[0] * ar;
                    let fr = f[0] - fp;
                    let p = to_mm(*c);
                    if p[2] < -0.5 {
                        parts.pieds += f[0];
                        for i in 0..3 {
                            if p[2] >= z_cut_mm[i] {
                                parts.pieds_haut[i] += f[0];
                            }
                        }
                        continue;
                    }
                    parts.frott += fr;
                    let t = &mut tranches[tranche(c[0])];
                    t[0] += fp;
                    t[1] += fr;
                    if p[0] < ahmed::RAYON {
                        parts.k += fp;
                        cpmax = cpmax.max((pw - pref) / (0.5 * (u as f64).powi(2)));
                    } else if nrm[0] > 0.9 && p[0] > ahmed::LONGUEUR - 1.0 {
                        parts.b += fp;
                    } else if nrm[0] > 0.05 && nrm[2] > 0.05 && p[0] > xs {
                        parts.s += fp;
                    } else {
                        parts.autres += fp;
                    }
                }
                parts.cp_arret += cpmax;
            }
        }
    }
    let wf = sim.take_wall_forces();
    let fex_x: f64 = wf.force.iter().map(|f| f[0]).sum();
    let duree = t0.elapsed().as_secs_f64();
    let ns = nsurf.max(1) as f64;
    let c = |v: f64| v / ns / q;
    let (ck, cs, cb, cautres, cf) = (c(parts.k), c(parts.s), c(parts.b), c(parts.autres), c(parts.frott));
    let cx_surf = ck + cs + cb + cautres + cf;
    let (cp_pieds, cp_haut) = (c(parts.pieds), parts.pieds_haut.map(c));
    println!("\n== Ahmed {phi}°, L = {l}, Re = {re:.3e}, {t_end} t* (moyenne sur {moy} t*, {nsnap} relevés), {duree:.0} s");
    println!(
        "Surface (caisse seule) : Cx = {cx_surf:.4} · C_K avant {ck:.4} · C_S lunette {cs:.4} · C_B culot {cb:.4} · pression ailleurs {cautres:.4} · frottement {cf:.4} · C_R = Cx − C_K − C_S − C_B = {:.4} (non relevé {:.2} %)",
        cx_surf - ck - cs - cb,
        100.0 * manque / ns
    );
    println!(
        "p∞ (section amont) : Cp = {:.4} par rapport à ρ = 1 · Cp au point d'arrêt {:.3}",
        pref_acc / nsnap.max(1) as f64 / (0.5 * (u as f64).powi(2)),
        parts.cp_arret / ns
    );
    println!("Pieds (surface) : Cx {cp_pieds:.4}, dont {cp_haut:.4?} au-dessus de la face basse des boîtes (z = {z_cut_mm:.0?} mm)");
    println!("Échange de quantité de mouvement (caisse et pieds) : Cx = {:.4}", fex_x / q);
    if bilan {
        let ud = u as f64;
        let m_ech: f64 = wf.mass.iter().sum();
        println!("Bilan de masse : absorbée par la paroi {:+.5}, entrant par la boîte ±0,1 L {:+.5} (2 ṁ / ρ U A) ; liens seuls {} mailles dont {} adhérentes", 2.0 * m_ech / (ud * body.area), 2.0 * boite_acc[0][3] / nsnap as f64 / (ud * body.area), wf.pos.len(), wf.adherent.iter().filter(|&&a| a).count());
        let v = visc_acc.map(|v| v / nsnap as f64 / q);
        println!("Contrainte visqueuse des faces (x− x+ y− y+ z− z+) : {v:+.4?}, somme {:+.4}", v.iter().sum::<f64>());
        for (t, nom) in temoins.iter().zip(["amont", "aval"]) {
            println!("Boîte témoin {nom} : Cx {:+.4}, masse {:+.5}", t[0] / nsnap as f64 / q, 2.0 * t[3] / nsnap as f64 / (ud * body.area));
        }
        let mut ech = [[0.0f64; 4]; 7];
        for (k, p) in wf.pos.iter().enumerate() {
            let t = if p[2] < z_caisse - hfin { 6 } else { tranche(p[0]) };
            ech[t][0] += wf.force[k][0] / q;
            ech[t][1] += if wf.adherent[k] { wf.force[k][0] / q } else { 0.0 };
            ech[t][2] += 2.0 * wf.mass[k] / (ud * body.area);
            ech[t][3] += if wf.adherent[k] { 2.0 * wf.mass[k] / (ud * body.area) } else { 0.0 };
        }
        for (k, nom) in ["nez", "partie droite", "arête de toit ± 2", "lunette et flancs", "2 dernières mailles", "culot", "pieds"].iter().enumerate() {
            println!(
                "  {nom} : surface pression {:+.4} frottement {:+.4} · échange {:+.4} (dont adhérentes {:+.4}) · masse {:+.5} (adhérentes {:+.5})",
                c(tranches[k][0]), c(tranches[k][1]), ech[k][0], ech[k][1], ech[k][2], ech[k][3]
            );
        }
    }
    let mut bx = Vec::new();
    for (i, b) in boites.iter().enumerate() {
        if let Some((kb, lo, hi)) = b {
            let cp_haut = cp_haut[i];
            let cx = boite_acc[i][0] / nsnap.max(1) as f64 / q;
            let vol: f64 = (0..3).map(|k| (hi[k] - lo[k]) as f64 / gs[*kb].2).product();
            bx.push((vol, cx - cp_haut));
            println!("Boîte ±{} L : Cx = {:.4} (pieds compris), {:.4} sans le haut des pieds (grille {kb})", marges[i], cx, cx - cp_haut);
        }
    }
    println!("Histoire de la boîte ±0.1 L (pieds compris, tous les ½ t*) : {histo:.3?}");
    // Extrapolation linéaire à volume nul (moindres carrés).
    let cx_box0 = if bx.len() >= 2 {
        let nb = bx.len() as f64;
        let (mv, mc) = (bx.iter().map(|b| b.0).sum::<f64>() / nb, bx.iter().map(|b| b.1).sum::<f64>() / nb);
        let sl = bx.iter().map(|b| (b.0 - mv) * (b.1 - mc)).sum::<f64>() / bx.iter().map(|b| (b.0 - mv).powi(2)).sum::<f64>();
        let v = mc - sl * mv;
        println!("Boîte extrapolée à volume nul, sans les pieds : Cx = {v:.4}");
        v
    } else {
        f64::NAN
    };

    // Profils dans le plan de symétrie (champ moyen).
    let inv = 1.0 / nsnap.max(1) as f32;
    let mean_g = |k: usize, x: usize, y: usize, z: usize| -> Option<[f64; 4]> {
        let c = x + gs[k].0[0] * (y + gs[k].0[1] * z);
        if solides[k][c] {
            return None;
        }
        Some(somme[k][c].map(|v| (v * inv) as f64))
    };
    let mean = |x: usize, y: usize, z: usize| mean_g(0, x, y, z);
    // Grille la plus fine qui couvre p (hors fantômes), et p dans cette grille.
    let place = |p: [f64; 3]| -> Option<(usize, [f64; 3])> {
        (0..gs.len()).rev().find_map(|k| {
            let (dg, o, s) = gs[k];
            let q = [0, 1, 2].map(|a| (p[a] - o[a]) * s);
            let b = if k == 0 { 0.0 } else { 4.0 };
            (0..3).all(|a| q[a] >= (if a == 2 && o[2] < 0.0 { 0.0 } else { b }) && q[a] < dg[a] as f64 - 1.0 - b).then_some((k, q))
        })
    };
    let interp = |p: [f64; 3]| -> Option<[f64; 4]> {
        let (kg, q) = place(p)?;
        let i = q.map(|v| v.floor() as usize);
        let w = [0, 1, 2].map(|k| q[k] - i[k] as f64);
        let mut out = [0.0; 4];
        for cc in 0..8 {
            let o = [cc & 1, (cc >> 1) & 1, (cc >> 2) & 1];
            let ww: f64 = (0..3).map(|k| if o[k] == 1 { w[k] } else { 1.0 - w[k] }).product();
            if ww == 0.0 {
                continue;
            }
            let v = mean_g(kg, i[0] + o[0], i[1] + o[1], i[2] + o[2])?;
            for k in 0..4 {
                out[k] += ww * v[k];
            }
        }
        Some(out)
    };
    let ub = 40.0;
    let fic = format!("{}/../validation/ahmed/lienhart_{}_y0.csv", env!("CARGO_MANIFEST_DIR"), phi.round() as i64);
    match std::fs::read_to_string(&fic) {
        Err(_) => println!("(pas de mesures pour {phi}° : {fic})"),
        Ok(txt) => {
            let path = format!("{sortie}/profils_{phi}_L{l}.csv");
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "releve,x_mm,z_mm,U_mes,W_mes,U_calc,W_calc").unwrap();
            // Par station : écart moyen |ΔU|/Ub et nombre de points.
            let mut st: Vec<(String, f64, f64, f64, usize)> = Vec::new();
            for line in txt.lines().filter(|s| !s.starts_with('#') && !s.starts_with("releve")) {
                let v: Vec<&str> = line.split(',').collect();
                let (x, z, um, wm): (f64, f64, f64, f64) = (v[1].parse().unwrap(), v[2].parse().unwrap(), v[3].parse().unwrap(), v[4].parse().unwrap());
                // Repère de Lienhart : x = 0 au culot, z = 0 sur le plancher (z = −½ du réseau).
                let p = [bb.x0 + (x + ahmed::LONGUEUR) / h, ymid, -0.5 + z / h];
                let Some(m) = interp(p) else { continue };
                let (uc, wc) = (ub * m[0] / u as f64, ub * m[2] / u as f64);
                writeln!(f, "{},{x},{z},{um},{wm},{uc:.3},{wc:.3}", v[0]).unwrap();
                let du = (uc - um).abs() / ub;
                match st.iter_mut().find(|s| s.0 == v[0] && s.1 == x) {
                    Some(s) => {
                        s.2 += du;
                        s.3 += (um < 0.0) as u8 as f64 - (uc < 0.0) as u8 as f64;
                        s.4 += 1;
                    }
                    None => st.push((v[0].to_string(), x, du, (um < 0.0) as u8 as f64 - (uc < 0.0) as u8 as f64, 1)),
                }
            }
            st.sort_by(|p, q| p.1.partial_cmp(&q.1).unwrap());
            println!("Profils U (plan de symétrie) : écart moyen |ΔU|/Ub par station (x depuis le culot, mm) ; ± : points en retour mesurés − calculés");
            let mut tot = (0.0, 0usize);
            let mut lunette = (0.0, 0usize);
            let mut sillage = (0.0, 0usize);
            for s in &st {
                print!("  {} x={:.0}: {:.3} ({} pts, ±{:.0})", s.0, s.1, s.2 / s.4 as f64, s.4, s.3);
                println!();
                tot.0 += s.2;
                tot.1 += s.4;
                if s.1 < 0.0 && s.1 > -260.0 {
                    lunette.0 += s.2;
                    lunette.1 += s.4;
                } else if s.1 > 0.0 {
                    sillage.0 += s.2;
                    sillage.1 += s.4;
                }
            }
            let mean = |p: (f64, usize)| p.0 / p.1.max(1) as f64;
            println!(
                "Écart moyen |ΔU|/Ub : tous {:.3} ({} pts) · au-dessus de la lunette {:.3} · sillage {:.3} → {path}",
                mean(tot),
                tot.1,
                mean(lunette),
                mean(sillage)
            );
        }
    }
    // Longueur de la bulle de culot dans le plan de symétrie : dernier point
    // en retour (U < 0) à mi-hauteur du culot.
    let zb = ahmed::GARDE + 0.5 * (ahmed::HAUTEUR - ahmed::LUNETTE * phi.to_radians().sin());
    let mut lrec = 0.0;
    let mut x = 0.0;
    while x < 1000.0 {
        if let Some(m) = interp([bb.x0 + (x + ahmed::LONGUEUR) / h, ymid, -0.5 + zb / h]) {
            if m[0] < 0.0 {
                lrec = x;
            }
        }
        x += 0.5 * h;
    }
    println!("Bulle de culot (U < 0 à z = {zb:.0} mm, y = 0) jusqu'à x = {lrec:.0} mm derrière le culot");
    // Soubassement : vitesse au milieu de la garde (z = 25 mm au-dessus du
    // plancher, y = 0) et débit sous la caisse (|y| < ½ largeur, entre le
    // plancher et le dessous), rapporté à U∞ · garde · largeur.
    {
        let mut ligne = String::new();
        for xm in [-100.0, 50.0, 150.0, 350.0, 550.0, 800.0, 1000.0, 1044.0 + 17.0] {
            if let Some(m) = interp([bb.x0 + xm / h, ymid, -0.5 + 25.0 / h]) {
                ligne += &format!(" x={xm:.0}:{:.1}", ub * m[0] / u as f64);
            }
        }
        println!("Soubassement, U (m/s) à z = 25 mm, y = 0 (x depuis l'avant) :{ligne}");
        // Pression totale Cp0 = (p − p∞)/q + |u|²/U² et ν̃/ν (instantané),
        // même ligne : la perte de charge sous la caisse.
        let pinf = pref_acc / nsnap.max(1) as f64;
        let qd = 0.5 * (u as f64).powi(2);
        let nuts: Vec<Vec<f32>> = (0..gs.len()).map(|k| sim.grid(k).nu_tilde()).collect();
        let nut = &nuts[0];
        let mut ligne = String::new();
        for xm in [-100.0, 50.0, 150.0, 350.0, 550.0, 800.0, 1000.0, 1044.0 + 17.0] {
            let p = [bb.x0 + xm / h, ymid, -0.5 + 25.0 / h];
            if let Some(m) = interp(p) {
                let cp = ((m[3] - 1.0) / 3.0 - pinf) / qd;
                let v2 = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) / (u as f64).powi(2);
                let (kg, q) = place(p).unwrap();
                let dg = gs[kg].0;
                let i = q[0].round() as usize + dg[0] * (q[1].round() as usize + dg[1] * q[2].round() as usize);
                ligne += &format!(" x={xm:.0}:{:.2}/{:.2}/{:.0}", cp, cp + v2, nuts[kg][i] as f64 / gs[kg].2 / nu);
            }
        }
        println!("Soubassement, Cp / Cp0 / ν̃/ν à z = 25 mm, y = 0 :{ligne}");
        // Près du sol, de l'entrée au nez (y = 0) : U/U∞ aux rangs z = 0..3
        // et ν̃/ν au rang 0.
        let mut ligne = String::new();
        for f in [0.02, 0.25, 0.5, 0.75, 0.9] {
            let xi = (f * bb.x0).round() as usize;
            let yi = ymid.round() as usize;
            let us: Vec<String> = (0..4).map(|zi| mean(xi, yi, zi).map_or("-".into(), |m| format!("{:.2}", m[0] / u as f64))).collect();
            ligne += &format!(" x={:.0}mm:[{}] ν̃/ν {:.0} ;", (xi as f64 - bb.x0) * h, us.join(" "), nut[xi + d[0] * (yi + d[1] * 0)] as f64 / nu);
        }
        println!("Sol amont, U/U∞ aux rangs 0–3 (x depuis le nez) :{ligne}");
        // Niveau de pression de la veine loin de la maquette : Cp au plafond
        // et au bord latéral (y = 0 de la veine, mi-hauteur), le long de x.
        let mut ligne = String::new();
        for xm in [-1000.0, -500.0, 0.0, 500.0, 1044.0, 1544.0, 2088.0] {
            let xi = (bb.x0 + xm / h).round();
            if xi < 1.0 || xi >= (d[0] - 1) as f64 {
                continue;
            }
            let xi = xi as usize;
            let cp = |m: Option<[f64; 4]>| m.map_or(f64::NAN, |m| ((m[3] - 1.0) / 3.0 - pinf) / qd);
            let haut = cp(mean(xi, ymid.round() as usize, d[2] - 1));
            let cote = cp(mean(xi, 0, (z_caisse + 0.5 * ahmed::HAUTEUR / h).round() as usize));
            ligne += &format!(" x={xm:.0}:{haut:.3}/{cote:.3}");
        }
        println!("Veine, Cp plafond / bord latéral (x depuis le nez) :{ligne}");
        let mut ligne = String::new();
        for xm in [150.0, 450.0, 800.0, 1000.0] {
            let xi = (bb.x0 + xm / h).round() as usize;
            let (mut qs, mut aire) = (0.0f64, 0.0f64);
            let sf = gs.last().unwrap().2;
            let ny = (0.5 * ahmed::LARGEUR / h * sf).floor() as i64;
            for dy in -ny..=ny {
                let yi = ((ymid + dy as f64 / sf) * sf).round() / sf;
                for zi in 0..(d[2] as f64 * sf) as usize {
                    // Grille fine : nœuds depuis le plan du sol (trapèzes).
                    let (dz, w) = if gs.len() > 1 { (0.0, if zi == 0 { 0.5 } else { 1.0 }) } else { (0.5, 1.0) };
                    let zmm = (zi as f64 + dz) / sf * h;
                    if zmm > ahmed::GARDE {
                        break;
                    }
                    if let Some(m) = interp([xi as f64, yi, (zi as f64 + dz) / sf - 0.5]) {
                        qs += w * m[0] / u as f64;
                    }
                    aire += w;
                }
            }
            ligne += &format!(" x={xm:.0}:{:.3}", qs / aire.max(1.0));
        }
        println!("Soubassement, débit / (U∞ · garde · largeur) :{ligne}");
    }
    if sim.vles {
        // VLES : réduction de ν_t (filtre de maille) là où le k-ε RANS est
        // actif (ν_t > 10 ν), en avant et en arrière du culot.
        let (vt, ke) = (sim.nu_tilde(), sim.k_eps());
        let xc = bb.x0 + ahmed::LONGUEUR / h;
        let (mut av, mut ar) = ([0.0f64; 3], [0.0f64; 3]);
        for (i, (&v, &[k, e])) in vt.iter().zip(&ke).enumerate() {
            let nr = lbm::sa::nu_ke(k, e) as f64;
            if nr > 10.0 * nu {
                let acc = if (i % sim.nx) as f64 > xc { &mut ar } else { &mut av };
                acc[0] += 1.0;
                acc[1] += v as f64 / nr;
                acc[2] += ((v as f64) < 0.5 * nr) as u8 as f64;
            }
        }
        for (nom, a) in [("devant le culot", av), ("derrière", ar)] {
            println!("VLES {nom} : {:.0} mailles à ν_t RANS > 10 ν, ν_t/ν_RANS moyen {:.3}, {:.0} % réduites de plus de moitié", a[0], a[1] / a[0].max(1.0), 100.0 * a[2] / a[0].max(1.0));
        }
    }
    let res = format!("{sortie}/resultats.csv");
    let neuf = !std::path::Path::new(&res).exists();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&res).unwrap();
    if neuf {
        writeln!(f, "phi,L,marge,t,moy,mailles_M,blocage,cx_surface,c_k,c_s,c_b,c_r,cx_boite0,cx_echange,cx_pieds,bulle_mm,duree_s,boites,mailles_tout_M,cx_boite01").unwrap();
    }
    writeln!(
        f,
        "{phi},{l},{marge},{t_end},{moy},{:.1},{:.4},{cx_surf:.4},{ck:.4},{cs:.4},{cb:.4},{:.4},{cx_box0:.4},{:.4},{cp_pieds:.4},{lrec:.0},{duree:.0},{},{:.1},{:.4}",
        n as f64 / 1e6,
        info.blockage,
        cx_surf - ck - cs - cb,
        fex_x / q,
        fines.replace(',', " "),
        mailles as f64 / 1e6,
        bx.first().map_or(f64::NAN, |b| b.1)
    )
    .unwrap();
}
