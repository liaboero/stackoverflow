//! Paroi volumique par surfels (Chen, Teixeira et Molvig 1998, « Digital
//! physics approach to computational fluid dynamics » ; celle de PowerFLOW) :
//! préparation sur le processeur des tables du GPU (`gpu3d`, passe `surfel3d`).
//!
//! Géométrie : `surfel::build_axis` (morceaux du maillage par voxel,
//! parallélépipèdes balayés Pᵢ = |cᵢ·n| A et leurs parts exactes dans chaque
//! voxel, volumes fluides V des voxels coupés).
//!
//! Un pas, en populations f (nombres de particules V f) :
//!
//! - rassemblement : le surfel s reçoit, pour chaque direction entrante i
//!   (cᵢ·n < 0), Γᵢⁿ = Σ_y w_{s,i}(y) f*ᵢ(y), parts de son parallélépipède
//!   dans les voxels y, populations après collision ;
//! - réflexion : Γᵒᵘᵗ de la direction sortante opposée = Γⁱⁿ (rebond, masse
//!   et quantité de mouvement normale renvoyées exactement), plus, avec la loi
//!   de paroi, une perturbation de forme d'équilibre (moments 0 et 1) qui
//!   rend la part spéculaire de la quantité de mouvement tangentielle : la
//!   contrainte transmise au corps est ρ u_τ² A (voir `wall_law_matrix`) ;
//! - dispersion et propagation : la maille x reçoit, dans la direction i,
//!   la part transmise de la maille amont y = x − cᵢ, Tᵢ(x) f*ᵢ(y) avec
//!   Tᵢ(x) = V_y − Σ_s w_{s,i}(y) (ce qui n'a touché aucun surfel), plus
//!   Σ_s w_{s,i}(x) Γᵒᵘᵗ_{s,i} / P_{s,i}, le tout divisé par
//!   Dᵢ(x) = Tᵢ(x) + Σ_s w_{s,i}(x).
//!
//! Géométrie exacte : Dᵢ(x) = V_x (ce qui entre dans le volume fluide de x
//! est ce qui sort de celui de y, moins ce qui frappe la paroi, plus ce
//! qu'elle émet), et la masse Σ V f est conservée exactement. Le diviseur
//! Dᵢ(x) plutôt que V_x garde une combinaison convexe (état uniforme au
//! repos conservé, pas d'amplification dans les petits voxels) là où la
//! géométrie discrète s'écarte de l'identité (parallélépipèdes qui se
//! recouvrent dans un coin rentrant, bord de fuite plus mince qu'un voxel) ;
//! l'écart est relevé (`Stats`).

use std::collections::HashMap;

use rayon::prelude::*;

use crate::stl::Tri;
use crate::surfel::{self, Level, C19};

/// Type d'une maille solide (comme `gpu3d::SOLID`).
pub const SOLID: u32 = 0xffff_ffff;
/// Volume fluide en dessous duquel un voxel coupé est solide (zéro numérique
/// de la découpe, pas un réglage).
pub const VMIN: f64 = 1e-9;

pub fn w19(i: usize) -> f64 {
    let c = C19[i];
    match c[0].abs() + c[1].abs() + c[2].abs() {
        0 => 1.0 / 3.0,
        1 => 1.0 / 18.0,
        _ => 1.0 / 36.0,
    }
}

/// Direction opposée (ordre de `C19` : 2p + 1 ↔ 2p + 2).
pub fn opp19(i: usize) -> usize {
    if i == 0 {
        0
    } else if i % 2 == 1 {
        i + 1
    } else {
        i - 1
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cvec(i: usize) -> [f64; 3] {
    C19[i].map(|v| v as f64)
}

/// Valeurs et vecteurs propres d'une matrice symétrique 4 × 4 (Jacobi).
fn jacobi4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [[0.0; 4]; 4];
    for (k, r) in v.iter_mut().enumerate() {
        r[k] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..4).flat_map(|p| (p + 1..4).map(move |q| (p, q))).map(|(p, q)| a[p][q] * a[p][q]).sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for r in v.iter_mut() {
                    let (vp, vq) = (r[p], r[q]);
                    r[p] = c * vp - s * vq;
                    r[q] = s * vp + c * vq;
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// Loi de paroi : perturbation des populations sortantes d'un surfel de
/// normale `n`, δⱼ = Pⱼ wⱼ (λ₀ + Λ·cⱼ) (Pⱼ = |cⱼ·n| A, directions sortantes),
/// qui ne change ni la masse ni la quantité de mouvement normale renvoyées
/// et ajoute ΔM (tangentiel) à la quantité de mouvement sortante :
/// (λ₀, Λ) = M ΔM / A. Rend M (colonnes : ΔM selon x, y, z ; composante
/// normale de ΔM ignorée). G = Σ |c·n| w φ φᵀ, φ = (1, c), est singulière
/// pour une normale d'axe (c·n = 1 pour toutes les sortantes : masse et
/// quantité de mouvement normale ne font qu'une contrainte) : pseudo-inverse.
pub fn wall_law_matrix(n: [f64; 3]) -> [[f64; 4]; 3] {
    let mut g = [[0.0; 4]; 4];
    for i in 1..19 {
        let c = cvec(i);
        let cn = dot(c, n);
        if cn <= 0.0 {
            continue;
        }
        let phi = [1.0, c[0], c[1], c[2]];
        for a in 0..4 {
            for b in 0..4 {
                g[a][b] += cn * w19(i) * phi[a] * phi[b];
            }
        }
    }
    let (ev, v) = jacobi4(g);
    let emax = ev.iter().fold(0.0f64, |m, &e| m.max(e.abs()));
    let mut gp = [[0.0; 4]; 4];
    for k in 0..4 {
        if ev[k].abs() <= 1e-10 * emax {
            continue;
        }
        for a in 0..4 {
            for b in 0..4 {
                gp[a][b] += v[a][k] * v[b][k] / ev[k];
            }
        }
    }
    // Colonne a : G⁺ (0, (I − n nᵀ) e_a).
    let mut m = [[0.0; 4]; 3];
    for (a, col) in m.iter_mut().enumerate() {
        for b in 0..3 {
            let pba = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
            for k in 0..4 {
                col[k] += gp[k][1 + b] * pba;
            }
        }
    }
    m
}

/// Écarts de la géométrie discrète, relevés à la préparation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub surfels: usize,
    pub receivers: usize,
    /// Volume balayé tombé hors de la grille ou dans un voxel solide.
    pub dropped: f64,
    /// Volume rassemblé en trop (parallélépipèdes qui se recouvrent dans un
    /// voxel au-delà de son volume fluide), retiré par mise à l'échelle.
    pub over_gathered: f64,
    /// max et somme de |V_x − Dᵢ(x)| sur les mailles réceptrices.
    pub max_mismatch: f64,
    pub sum_mismatch: f64,
    /// Directions sans aucune source (Dᵢ = 0) : rebond simple du nœud.
    pub fallback: usize,
    /// Volume transmis vers une maille solide (somme sur les directions de
    /// V_y − Σ w, y fluide, y + cᵢ solide) : perdu (nul pour une géométrie
    /// exacte ; les bords d'une grille fine relèvent des raccords).
    pub leak: f64,
    /// Voxels traversés par deux faces opposées (paroi plus mince qu'un voxel).
    pub thin: usize,
    /// Entrées des relevés de vitesse (somme sur les surfels), surfels sans relevé.
    pub probe_entries: usize,
    pub no_probe: usize,
}

/// Tables de la paroi volumique d'une grille boîte.
pub struct SurfelSetup {
    pub dims: [usize; 3],
    /// Volume fluide de chaque maille (rang x + nx (y + ny z)) : 1 fluide, 0 solide.
    pub vol: Vec<f32>,
    /// Mailles réceptrices (rang croissant) : leur propagation passe par les surfels.
    pub wall_cells: Vec<u32>,
    /// Par maille réceptrice et direction 1..18 : poids de la population
    /// propagée T/D, ou −1 (aucune source : rebond simple).
    pub recv_a: Vec<f32>,
    /// Entrées de chaque (maille réceptrice, direction) : `recv[recv_start[18 r + i − 1] ..
    /// recv_start[18 r + i]]`, (case 9 s + p de Γᵒᵘᵗ/P, poids w/D).
    pub recv_start: Vec<u32>,
    pub recv: Vec<(u32, f32)>,
    /// Surfels gardés : normale, aire, centre (coordonnées de la grille).
    pub normal: Vec<[f64; 3]>,
    pub area: Vec<f64>,
    pub center: Vec<[f64; 3]>,
    /// Rassemblement de la paire p du surfel s : `gath[gath_start[9 s + p] .. gath_start[9 s + p + 1]]`,
    /// (maille, poids w).
    pub gath_start: Vec<u32>,
    pub gath: Vec<(u32, f32)>,
    /// Effort de la pression de référence (ρ = 1, repos) par surfel : nul en
    /// somme sur une surface fermée entière.
    pub rest_force: Vec<[f64; 3]>,
    /// Par surfel et paire : 1 / Σ des poids de dispersion gardés (mailles
    /// réceptrices) ; Γᵒᵘᵗ fois cette valeur est la densité dispersée, et la
    /// masse émise est rendue exactement (0 : rien de gardé).
    pub scat_inv: Vec<f64>,
    /// Relevé de la vitesse de chaque surfel (`probe_fit`) :
    /// `probe[probe_start[s] .. probe_start[s + 1]]`, (maille, α, β) : la
    /// pente à la paroi de la vitesse est Σ α u, sa valeur à la hauteur
    /// `PROBE_H` au-dessus du surfel Σ β u (vide : pas de relevé possible).
    pub probe_start: Vec<u32>,
    pub probe: Vec<(u32, f32, f32)>,
    /// Rebond miroir (`mirror_on`) : cibles de la paire p du surfel s,
    /// `mt_start[9 s + p] .. mt_start[9 s + p + 1]` (une par maille
    /// réceptrice de son parallélépipède, rang t global) ; sources de la
    /// cible t, `msub[msub_start[t] .. msub_start[t + 1]]`, (maille y, M/w_x) :
    /// la densité rebondie reçue par x est Σ (M/w_x) f*_entrante(y). Les
    /// entrées `recv` d'indice k ≥ 9 n (n surfels) désignent la cible k − 9 n.
    /// Vides sans l'option.
    pub mt_start: Vec<u32>,
    pub msub_start: Vec<u32>,
    pub msub: Vec<(u32, f32)>,
    /// Reconstruction linéaire (`recon_on`) : par entrée de `gath` et de
    /// `msub`, (maille y', pente M κ) ; cases r après les cibles du miroir,
    /// (y, y', direction) : f*(y') − f*(y) (entrées `recv` d'indice
    /// 9 n + T + r). Vides sans l'option.
    pub gath_k: Vec<(u32, f32)>,
    pub msub_k: Vec<(u32, f32)>,
    pub rec: Vec<(u32, u32, u32)>,
    pub stats: Stats,
}

/// Rebond miroir des surfels (`SOUFFLERIE_SURFELS_MIROIR=1`) : la population
/// rassemblée dans chaque voxel ressort là où le rebond géométrique l'envoie
/// (`surfel::mirror_overlaps`), au lieu d'être répartie uniformément sur le
/// parallélépipède. La perturbation de la loi de paroi reste uniforme.
pub fn mirror_on() -> bool {
    std::env::var("SOUFFLERIE_SURFELS_MIROIR").is_ok_and(|v| v == "1")
}

/// Reconstruction linéaire des populations des voxels coupés
/// (`SOUFFLERIE_SURFELS_RECON=1`, implique le rebond miroir) : chaque part
/// rassemblée, rebondie ou transmise prend la valeur du profil
/// f(y) + g_n (r − r_y)·n_y en son centre, au lieu de la moyenne du voxel.
/// Les pentes des parts d'un voxel se compensent : masse exacte.
pub fn recon_on() -> bool {
    std::env::var("SOUFFLERIE_SURFELS_RECON").is_ok_and(|v| v == "1")
}

/// Hauteur du relevé de la loi de paroi au-dessus du surfel (mailles), celle
/// de la loi de paroi de Bouzidi (`WM_H` de `gpu3d`).
pub const PROBE_H: f64 = 2.0;
/// Mailles du relevé : nœuds entièrement fluides à une hauteur η de la paroi
/// dans [PROBE_ETA0, PROBE_ETA1] et à moins de PROBE_R de la normale du surfel.
pub const PROBE_ETA0: f64 = 0.5;
pub const PROBE_ETA1: f64 = 3.0;
pub const PROBE_R: f64 = 1.0;

/// Résout le système symétrique `a x = b` (élimination de Gauss avec pivot
/// partiel) ; None s'il est singulier.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    let scale = (0..N).map(|k| a[k][k].abs()).fold(0.0f64, f64::max);
    for k in 0..N {
        let p = (k..N).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() <= 1e-10 * scale {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..N {
            let r = a[i][k] / a[k][k];
            for j in k..N {
                a[i][j] -= r * a[k][j];
            }
            b[i] -= r * b[k];
        }
    }
    let mut x = [0.0; N];
    for k in (0..N).rev() {
        let s: f64 = (k + 1..N).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - s) / a[k][k];
    }
    Some(x)
}

/// Relevé de la vitesse au-dessus d'un surfel (centre `c`, normale `n`) :
/// moindres carrés sur les nœuds `pts` (position, hauteur η = (x − c)·n > 0)
/// du profil u = η (a + d·ξ) + b η², nul à la paroi (ξ : position le long
/// de la paroi, pente variable d'un bord à l'autre du relevé). Rend, pour
/// chaque nœud, (α, β) : a = Σ α u (pente à la paroi au pied du surfel) et
/// u(h) = Σ β u (h = `PROBE_H`). Le profil de Poiseuille est exactement de
/// cette forme : la paroi relevée est à sa place exacte, quelle que soit la
/// découpe des voxels. Moins de 6 nœuds, ou système singulier : profil
/// u = a η + b η² seul ; moins de 3 : None.
pub fn probe_fit(c: [f64; 3], n: [f64; 3], pts: &[[f64; 3]]) -> Option<Vec<(f64, f64)>> {
    let e = if n[0].abs() < 0.6 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t1 = {
        let d = dot(e, n);
        let v = [0, 1, 2].map(|a| e[a] - d * n[a]);
        let l = dot(v, v).sqrt();
        v.map(|x| x / l)
    };
    let t2 = [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]];
    let rows: Vec<[f64; 4]> = pts
        .iter()
        .map(|p| {
            let r = [0, 1, 2].map(|a| p[a] - c[a]);
            let eta = dot(r, n);
            [eta, eta * eta, eta * dot(r, t1), eta * dot(r, t2)]
        })
        .collect();
    let h = PROBE_H;
    fn fit<const N: usize>(rows: &[[f64; 4]], h: f64) -> Option<Vec<(f64, f64)>> {
        let mut g = [[0.0; N]; N];
        for r in rows {
            for i in 0..N {
                for j in 0..N {
                    g[i][j] += r[i] * r[j];
                }
            }
        }
        // Lignes de G⁻¹ pour a et b : G⁻¹ e₀ et G⁻¹ e₁ (G symétrique).
        let mut e0 = [0.0; N];
        e0[0] = 1.0;
        let mut e1 = [0.0; N];
        e1[1] = 1.0;
        let ga = solve(g, e0)?;
        let gb = solve(g, e1)?;
        Some(
            rows.iter()
                .map(|r| {
                    let al: f64 = (0..N).map(|k| ga[k] * r[k]).sum();
                    let bl: f64 = (0..N).map(|k| gb[k] * r[k]).sum();
                    (al, h * al + h * h * bl)
                })
                .collect(),
        )
    }
    if rows.len() >= 6 {
        if let Some(v) = fit::<4>(&rows, h) {
            return Some(v);
        }
    }
    if rows.len() >= 3 {
        return fit::<2>(&rows, h);
    }
    None
}

/// Tables d'une grille de dimensions `dims` pour le maillage `tris`
/// (coordonnées de la grille, normales sortantes). `wrap` : axes
/// périodiques (sinon, hors de la grille : perdu) ; `ghost` : couronne de
/// mailles fantômes (grille fine imbriquée), ni réceptrices ni calculées.
/// Colonnes des fractions solides selon l'axe de plus grande aire projetée.
pub fn prepare(tris: &[Tri], dims: [usize; 3], wrap: [bool; 3], ghost: bool) -> SurfelSetup {
    let [nx, ny, nz] = dims;
    let ns = nx * ny * nz;
    // Axe des colonnes : plus grande aire projetée Σ |A_a|.
    let mut proj = [0.0f64; 3];
    for t in tris {
        let (u, v) = ([0, 1, 2].map(|a| t[1][a] - t[0][a]), [0, 1, 2].map(|a| t[2][a] - t[0][a]));
        let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for a in 0..3 {
            proj[a] += cr[a].abs();
        }
    }
    let ax = (0..3).fold(0, |b, a| if proj[a] > proj[b] { a } else { b });
    // Orientation : volume Σ A_ax c_ax (divergence, colonnes selon ax) ;
    // négatif, les normales rentrent (profil extrudé parcouru dans l'autre
    // sens) : triangles retournés.
    let vsign: f64 = tris
        .iter()
        .map(|t| {
            let (u, v) = ([0, 1, 2].map(|a| t[1][a] - t[0][a]), [0, 1, 2].map(|a| t[2][a] - t[0][a]));
            let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            0.5 * cr[ax] * (t[0][ax] + t[1][ax] + t[2][ax]) / 3.0
        })
        .sum();
    let flipped: Vec<Tri>;
    let tris = if vsign < 0.0 {
        flipped = tris.iter().map(|t| [t[0], t[2], t[1]]).collect();
        &flipped[..]
    } else {
        tris
    };
    let ls = surfel::build_axis(tris, &[Level::base()], ax).remove(0);
    let rank = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let cell_of = |v: [i32; 3]| -> Option<usize> {
        let mut p = [0usize; 3];
        for a in 0..3 {
            let n = dims[a] as i32;
            let q = if wrap[a] { v[a].rem_euclid(n) } else { v[a] };
            if q < 0 || q >= n {
                return None;
            }
            p[a] = q as usize;
        }
        Some(rank(p[0], p[1], p[2]))
    };
    let is_ghost = |c: usize| {
        ghost && {
            let (x, y, z) = (c % nx, (c / nx) % ny, c / (nx * ny));
            x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1
        }
    };
    // Volumes fluides : dans la boîte englobante du maillage (+ 2), le reste fluide.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for t in tris {
        for p in t {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    let b0: [usize; 3] = [0, 1, 2].map(|a| ((lo[a] - 2.5).floor().max(0.0) as usize).min(dims[a] - 1));
    let b1: [usize; 3] = [0, 1, 2].map(|a| ((hi[a] + 2.5).ceil().max(0.0) as usize).min(dims[a] - 1));
    let mut vol = vec![1.0f64; ns];
    if tris.iter().len() > 0 {
        vol.par_chunks_mut(nx * ny).enumerate().for_each(|(z, sl)| {
            if z < b0[2] || z > b1[2] {
                return;
            }
            for y in b0[1]..=b1[1] {
                for x in b0[0]..=b1[0] {
                    let f = ls.fractions.fluid([x as i32, y as i32, z as i32]);
                    sl[x + nx * y] = if f < VMIN { 0.0 } else { f.min(1.0) };
                }
            }
        });
    }
    // Paroi mince (bord de fuite) : voxels traversés par deux faces
    // opposées (normales à plus de 120°), où les deux côtés partagent une
    // maille (relevé seulement ; voir README).
    let thin = {
        let mut by_voxel: HashMap<usize, Vec<[f64; 3]>> = HashMap::new();
        for sf in &ls.surfels {
            if let Some(c) = cell_of(sf.voxel) {
                by_voxel.entry(c).or_default().push(sf.normal);
            }
        }
        by_voxel.values().filter(|ns| ns.iter().any(|a| ns.iter().any(|b| dot(*a, *b) < -0.5))).count()
    };
    let vol = vol;
    let vol64 = |c: usize| vol[c];
    let mut stats = Stats::default();
    // Surfels gardés : voxel dans la grille (sans repli périodique, une seule
    // image de la surface).
    let keep: Vec<usize> = (0..ls.surfels.len())
        .filter(|&s| (0..3).all(|a| ls.surfels[s].voxel[a] >= 0 && (ls.surfels[s].voxel[a] as usize) < dims[a]))
        .collect();
    // Parts par paire : (maille, w) dans le fluide de la grille.
    let mut pairs: Vec<[Vec<(usize, f64)>; 9]> = Vec::with_capacity(keep.len());
    let mut dropped = 0.0;
    for &s in &keep {
        let mut pr: [Vec<(usize, f64)>; 9] = Default::default();
        for (p, slot) in pr.iter_mut().enumerate() {
            for o in ls.weights(s, 2 * p + 1) {
                match cell_of(o.voxel) {
                    Some(c) if vol[c] > 0.0 => slot.push((c, o.vol)),
                    _ => dropped += o.vol,
                }
            }
        }
        pairs.push(pr);
    }
    stats.dropped = dropped;
    // Directions entrante et sortante de chaque paire.
    let dirs = |s: usize, p: usize| -> Option<(usize, usize)> {
        let cn = dot(cvec(2 * p + 1), ls.surfels[s].normal);
        if cn > 0.0 {
            Some((2 * p + 1, 2 * p + 2))
        } else if cn < 0.0 {
            Some((2 * p + 2, 2 * p + 1))
        } else {
            None
        }
    };
    // Volumes rassemblés (direction entrante) et émis (sortante) par maille.
    let mut win: HashMap<usize, [f64; 19]> = HashMap::new();
    let mut wout: HashMap<usize, [f64; 19]> = HashMap::new();
    for (k, &s) in keep.iter().enumerate() {
        for p in 0..9 {
            let Some((o, i)) = dirs(s, p) else { continue };
            for &(c, w) in &pairs[k][p] {
                win.entry(c).or_insert([0.0; 19])[i] += w;
                if !is_ghost(c) {
                    wout.entry(c).or_insert([0.0; 19])[o] += w;
                }
            }
        }
    }
    // Rassemblement plus grand que le volume fluide : parts réduites
    // d'autant (la maille ne cède pas plus qu'elle n'a).
    let mut gscale: HashMap<(usize, usize), f64> = HashMap::new();
    for (&c, w) in &win {
        for i in 1..19 {
            if w[i] > vol64(c) + 1e-12 {
                stats.over_gathered += w[i] - vol64(c);
                gscale.insert((c, i), vol64(c) / w[i]);
            }
        }
    }
    let win_at = |c: usize, i: usize| -> f64 { win.get(&c).map_or(0.0, |w| w[i]).min(vol64(c)) };
    // Rebond miroir et reconstruction linéaire (`recon_on`, qui l'implique).
    let recon = recon_on();
    let mirror = mirror_on() || recon;
    let nk = keep.len();
    let mirrors: Vec<Vec<Vec<([i32; 3], [i32; 3], f64, [f64; 3])>>> = if mirror {
        keep.par_iter().map(|&s| (0..9).map(|p| ls.mirror(s, p)).collect()).collect()
    } else {
        Vec::new()
    };
    // Reconstruction : par maille rassemblée y, normale n_y, centre de sa
    // partie fluide (décalage au nœud), maille voisine y' entièrement fluide
    // le long de la normale et distance normale entre leurs centres. La
    // population de y est lue comme le profil f(y) + g_n (r − r_y)·n_y,
    // g_n = (f(y') − f(y)) / ((r_y' − r_y)·n_y).
    let info: HashMap<usize, ([f64; 3], [f64; 3], usize, f64)> = if recon {
        // Plan local des surfels du voxel (aire), et normales des surfels qui
        // rassemblent dans les mailles sans surfel.
        let mut own: HashMap<usize, ([f64; 3], [f64; 3], f64, Vec<[f64; 3]>)> = HashMap::new();
        let mut near: HashMap<usize, [f64; 3]> = HashMap::new();
        for (k, &s) in keep.iter().enumerate() {
            let sf = &ls.surfels[s];
            if let Some(c) = cell_of(sf.voxel) {
                let e = own.entry(c).or_insert(([0.0; 3], [0.0; 3], 0.0, Vec::new()));
                for a in 0..3 {
                    e.0[a] += sf.area * sf.normal[a];
                    e.1[a] += sf.area * (sf.center[a] - sf.voxel[a] as f64);
                }
                e.2 += sf.area;
                e.3.push(sf.normal);
            }
            for p in 0..9 {
                for &(c, w) in &pairs[k][p] {
                    let e = near.entry(c).or_insert([0.0; 3]);
                    for a in 0..3 {
                        e[a] += w * sf.normal[a];
                    }
                }
            }
        }
        let unit = |v: [f64; 3]| {
            let l = dot(v, v).sqrt();
            if l > 0.0 { Some(v.map(|x| x / l)) } else { None }
        };
        let mut info = HashMap::new();
        for (&c, nv) in &near {
            let node = [(c % nx) as i32, ((c / nx) % ny) as i32, (c / (nx * ny)) as i32];
            let (n, off) = match own.get(&c) {
                Some((an, ac, a, ns)) => {
                    let Some(n) = unit(*an) else { continue };
                    // Pas de paroi mince (bord de fuite : faces opposées dans le
                    // voxel) ; nez arrondi et arêtes gardés, plan moyen.
                    if ns.iter().any(|m| ns.iter().any(|q| dot(*m, *q) < -0.5)) {
                        continue;
                    }
                    let pc = ac.map(|v| v / a);
                    let (v, g) = surfel::planar_fluid_centroid([0.0; 3], n, dot(n, pc));
                    if v <= 0.0 {
                        continue;
                    }
                    (n, g)
                }
                None => {
                    let Some(n) = unit(*nv) else { continue };
                    if vol[c] < 1.0 {
                        continue;
                    }
                    (n, [0.0; 3])
                }
            };
            // Voisine entièrement fluide la plus alignée avec la normale.
            let mut best: Option<(f64, usize, f64)> = None;
            for i in 1..19 {
                let ci = cvec(i);
                let al = dot(ci, n) / dot(ci, ci).sqrt();
                if al <= 0.5 {
                    continue;
                }
                let q = [0, 1, 2].map(|a| node[a] + C19[i][a]);
                let Some(cn) = cell_of(q) else { continue };
                if vol[cn] < 1.0 || is_ghost(cn) {
                    continue;
                }
                if best.is_none_or(|b| al > b.0) {
                    best = Some((al, cn, dot([0, 1, 2].map(|a| ci[a] - off[a]), n)));
                }
            }
            if let Some((_, cn, den)) = best {
                if den > 1e-6 {
                    info.insert(c, (n, off, cn, den));
                }
            }
        }
        info
    } else {
        HashMap::new()
    };
    // Pente d'une part de volume de centre g de la maille y (nœud vy) :
    // (y', κ), κ = ((g − vy − décalage)·n_y) / dénominateur, bornée à ±1.
    let kappa = |cy: usize, vy: [i32; 3], g: [f64; 3]| -> Option<(usize, f64)> {
        let (n, off, cn, den) = info.get(&cy)?;
        let r = [0, 1, 2].map(|a| g[a] - vy[a] as f64 - off[a]);
        // Valeur de la part entre f(y) − Δ et f(y) + Δ (Δ = f(y') − f(y)) :
        // pas d'extrapolation au-delà d'une maille, pas d'extremum nouveau.
        Some((*cn, (dot(r, *n) / den).clamp(-1.0, 1.0)))
    };
    // Somme des pentes M κ rassemblées par (maille, direction entrante) : la
    // part transmise porte l'opposée (masse exacte).
    let mut acc: HashMap<(usize, usize), f64> = HashMap::new();
    // Pentes du rassemblement par (surfel, paire, maille).
    let mut gk: HashMap<(usize, usize, usize), (usize, f64)> = HashMap::new();
    // Réduction des pentes d'une (maille, direction) : la part transmise T
    // porte −Σ M κ, soit une pente −Σ M κ / T bornée elle aussi à ±1 ; au-delà,
    // toutes les pentes de cette (maille, direction) sont réduites d'autant
    // (masse exacte).
    let mut lim: HashMap<(usize, usize), f64> = HashMap::new();
    if recon {
        for pass in 0..2 {
            for (k, &s) in keep.iter().enumerate() {
                for p in 0..9 {
                    let Some((_, i)) = dirs(s, p) else { continue };
                    for &(vy, _, m, g) in &mirrors[k][p] {
                        let Some(cy) = cell_of(vy) else { continue };
                        if vol[cy] == 0.0 {
                            continue;
                        }
                        let Some((cn, kp)) = kappa(cy, vy, g) else { continue };
                        let sc = gscale.get(&(cy, i)).copied().unwrap_or(1.0);
                        if pass == 0 {
                            *acc.entry((cy, i)).or_insert(0.0) += m * sc * kp;
                        } else {
                            let e = gk.entry((k, p, cy)).or_insert((cn, 0.0));
                            e.1 += m * sc * kp * lim[&(cy, i)];
                        }
                    }
                }
            }
            if pass == 0 {
                for (&(c, i), a) in acc.iter_mut() {
                    let t = (vol64(c) - win_at(c, i)).max(0.0);
                    let r = if a.abs() > t { t / a.abs() } else { 1.0 };
                    lim.insert((c, i), r);
                    *a *= r;
                }
            }
        }
    }
    // Tables du rassemblement.
    let mut gath_start = vec![0u32];
    let mut gath: Vec<(u32, f32)> = Vec::new();
    let mut gath_k: Vec<(u32, f32)> = Vec::new();
    let mut rest_force = Vec::with_capacity(keep.len());
    for (k, &s) in keep.iter().enumerate() {
        let mut fr = [0.0f64; 3];
        for p in 0..9 {
            if let Some((_, i)) = dirs(s, p) {
                let ci = cvec(i);
                for &(c, w) in &pairs[k][p] {
                    let w = w * gscale.get(&(c, i)).copied().unwrap_or(1.0);
                    gath.push((c as u32, w as f32));
                    if recon {
                        let (cn, wk) = gk.get(&(k, p, c)).copied().unwrap_or((c, 0.0));
                        gath_k.push((cn as u32, wk as f32));
                    }
                    // Repos : Γⁱⁿ = Γᵒᵘᵗ = wᵢ Σ w, effort 2 cᵢ Γⁱⁿ.
                    for a in 0..3 {
                        fr[a] += 2.0 * ci[a] * w19(i) * w;
                    }
                }
            }
            gath_start.push(gath.len() as u32);
        }
        rest_force.push(fr);
    }
    // Entrées de dispersion par (maille, direction sortante) : (case 9 k + p, w),
    // ou, rebond miroir, (9 n + t, w) pour la cible t.
    let mut scat: HashMap<usize, Vec<(usize, u32, f64)>> = HashMap::new();
    let (mut mt_start, mut msub_start, mut msub) = (Vec::new(), Vec::new(), Vec::new());
    let mut msub_k: Vec<(u32, f32)> = Vec::new();
    if mirror {
        mt_start.push(0u32);
        msub_start.push(0u32);
    }
    for (k, &s) in keep.iter().enumerate() {
        for p in 0..9 {
            let Some((o, i)) = dirs(s, p) else {
                if mirror {
                    mt_start.push((msub_start.len() - 1) as u32);
                }
                continue;
            };
            for &(c, w) in &pairs[k][p] {
                if is_ghost(c) {
                    continue;
                }
                if mirror {
                    let t = msub_start.len() - 1;
                    for &(vy, vx, m, gm) in &mirrors[k][p] {
                        if cell_of(vx) != Some(c) {
                            continue;
                        }
                        let Some(cy) = cell_of(vy) else { continue };
                        if vol[cy] == 0.0 {
                            continue;
                        }
                        let g = gscale.get(&(cy, i)).copied().unwrap_or(1.0);
                        msub.push((cy as u32, (m * g / w) as f32));
                        if recon {
                            let (cn, kp) = kappa(cy, vy, gm).unwrap_or((cy, 0.0));
                            let r = lim.get(&(cy, i)).copied().unwrap_or(0.0);
                            msub_k.push((cn as u32, (m * g * kp * r / w) as f32));
                        }
                    }
                    msub_start.push(msub.len() as u32);
                    scat.entry(c).or_default().push((o, (9 * nk + t) as u32, w));
                } else {
                    scat.entry(c).or_default().push((o, (9 * k + p) as u32, w));
                }
            }
            if mirror {
                mt_start.push((msub_start.len() - 1) as u32);
            }
        }
    }
    // Mailles candidates : fluides, calculées, dans la boîte (+ 2), dont une
    // source amont est solide, coupée ou rassemblée, ou qui reçoivent des surfels.
    let candidates: Vec<usize> = (b0[2]..=b1[2])
        .into_par_iter()
        .flat_map_iter(|z| {
            let mut out = Vec::new();
            for y in b0[1]..=b1[1] {
                for x in b0[0]..=b1[0] {
                    let c = rank(x, y, z);
                    if vol[c] == 0.0 || is_ghost(c) {
                        continue;
                    }
                    let mut need = wout.contains_key(&c) || vol[c] < 1.0;
                    if !need {
                        for i in 1..19 {
                            let ci = C19[i];
                            let Some(yc) = cell_of([x as i32 - ci[0], y as i32 - ci[1], z as i32 - ci[2]]) else { continue };
                            if vol[yc] < 1.0 || win.get(&yc).is_some_and(|w| w[i] > 0.0) {
                                need = true;
                                break;
                            }
                        }
                    }
                    if need {
                        out.push(c);
                    }
                }
            }
            out
        })
        .collect();
    // Somme des poids de dispersion gardés par (surfel, paire).
    let mut scat_sum = vec![0.0f64; 9 * keep.len()];
    // Cible t → paire 9 k + p (rebond miroir).
    let mut t_pair = Vec::new();
    for kp in 0..mt_start.len().saturating_sub(1) {
        for _ in mt_start[kp]..mt_start[kp + 1] {
            t_pair.push(kp);
        }
    }
    for v in scat.values() {
        for &(_, k, w) in v {
            let k = k as usize;
            let kp = if k >= 9 * nk { t_pair[k - 9 * nk] } else { k };
            scat_sum[kp] += w;
        }
    }
    let scat_inv: Vec<f64> = scat_sum.iter().map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 }).collect();
    // Volume transmis vers le solide.
    stats.leak = (b0[2]..=b1[2])
        .into_par_iter()
        .map(|z| {
            let mut l = 0.0;
            for y in b0[1]..=b1[1] {
                for x in b0[0]..=b1[0] {
                    let c = rank(x, y, z);
                    if vol[c] == 0.0 {
                        continue;
                    }
                    for i in 1..19 {
                        let ci = C19[i];
                        let dst = cell_of([x as i32 + ci[0], y as i32 + ci[1], z as i32 + ci[2]]);
                        if dst.is_some_and(|d| vol[d] == 0.0) {
                            l += (vol64(c) - win_at(c, i)).max(0.0);
                        }
                    }
                }
            }
            l
        })
        .sum();
    // Cases des différences f*(y') − f*(y) de la reconstruction, après les
    // cibles du miroir.
    let mut rec: Vec<(u32, u32, u32)> = Vec::new();
    let rec_slot = msub_start.len().saturating_sub(1) as u32;
    let mut wall_cells = Vec::new();
    let mut recv_a = Vec::new();
    let mut recv_start = vec![0u32];
    let mut recv = Vec::new();
    for c in candidates {
        let (x, y, z) = ((c % nx) as i32, ((c / nx) % ny) as i32, (c / (nx * ny)) as i32);
        let mut a_row = [1.0f32; 18];
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 18];
        let mut plain = true;
        for i in 1..19 {
            let ci = C19[i];
            // Source hors de la grille (axe non périodique : sol, entrée,
            // sortie) : population fournie par la condition du bord, comme
            // d'une maille entièrement fluide.
            let t = match cell_of([x - ci[0], y - ci[1], z - ci[2]]) {
                Some(yc) if vol[yc] > 0.0 => (vol64(yc) - win_at(yc, i)).max(0.0),
                Some(_) => 0.0,
                None if ghost => 0.0,
                None => 1.0,
            };
            let ents: Vec<(u32, f64)> = scat.get(&c).map_or(Vec::new(), |v| v.iter().filter(|e| e.0 == i).map(|e| (e.1, e.2)).collect());
            let wo: f64 = ents.iter().map(|e| e.1).sum();
            let d = t + wo;
            if (t - 1.0).abs() < 1e-12 && ents.is_empty() {
                continue;
            }
            plain = false;
            let mm = (vol64(c) - d).abs();
            stats.max_mismatch = stats.max_mismatch.max(mm);
            stats.sum_mismatch += mm;
            if d < 1e-12 {
                a_row[i - 1] = -1.0;
                stats.fallback += 1;
                continue;
            }
            a_row[i - 1] = (t / d) as f32;
            rows[i - 1] = ents.iter().map(|e| (e.0, (e.1 / d) as f32)).collect();
            // Reconstruction : part transmise de y prise au centre de ce qui
            // n'a frappé aucun surfel, pente −Σ M κ des parts rassemblées.
            if recon && t > 1e-9 {
                if let Some(yc) = cell_of([x - ci[0], y - ci[1], z - ci[2]]) {
                    if let (Some(&a), Some(&(_, _, cn, _))) = (acc.get(&(yc, i)), info.get(&yc)) {
                        if a != 0.0 {
                            let r = rec.len() as u32;
                            rec.push((yc as u32, cn as u32, i as u32));
                            rows[i - 1].push((9 * nk as u32 + rec_slot + r, (-a / d) as f32));
                        }
                    }
                }
            }
        }
        if plain {
            continue;
        }
        wall_cells.push(c as u32);
        recv_a.extend_from_slice(&a_row);
        for r in rows {
            recv.extend(r);
            recv_start.push(recv.len() as u32);
        }
    }
    // Relevés de vitesse : nœuds entièrement fluides et calculés au-dessus
    // de chaque surfel.
    let probes: Vec<Vec<(u32, f32, f32)>> = keep
        .par_iter()
        .map(|&s| {
            let (c, n) = (ls.surfels[s].center, ls.surfels[s].normal);
            let reach = PROBE_ETA1 + PROBE_R;
            let lo = c.map(|v| (v - reach).floor() as i32);
            let hi = c.map(|v| (v + reach).ceil() as i32);
            let mut pts = Vec::new();
            let mut cells = Vec::new();
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let p = [x as f64, y as f64, z as f64];
                        let r = [0, 1, 2].map(|a| p[a] - c[a]);
                        let eta = dot(r, n);
                        if !(PROBE_ETA0..=PROBE_ETA1).contains(&eta) {
                            continue;
                        }
                        let lat = dot(r, r) - eta * eta;
                        if lat > PROBE_R * PROBE_R {
                            continue;
                        }
                        let Some(cc) = cell_of([x, y, z]) else { continue };
                        if vol[cc] < 1.0 || is_ghost(cc) {
                            continue;
                        }
                        pts.push(p);
                        cells.push(cc as u32);
                    }
                }
            }
            match probe_fit(c, n, &pts) {
                Some(w) => cells.iter().zip(w).map(|(&cc, (a, b))| (cc, a as f32, b as f32)).collect(),
                None => Vec::new(),
            }
        })
        .collect();
    let mut probe_start = vec![0u32];
    let mut probe = Vec::new();
    for p in probes {
        probe.extend(p);
        probe_start.push(probe.len() as u32);
    }
    stats.surfels = keep.len();
    stats.receivers = wall_cells.len();
    stats.thin = thin;
    stats.probe_entries = probe.len();
    stats.no_probe = probe_start.windows(2).filter(|w| w[0] == w[1]).count();
    SurfelSetup {
        dims,
        vol: vol.iter().map(|&v| v as f32).collect(),
        wall_cells,
        recv_a,
        recv_start,
        recv,
        normal: keep.iter().map(|&s| ls.surfels[s].normal).collect(),
        area: keep.iter().map(|&s| ls.surfels[s].area).collect(),
        center: keep.iter().map(|&s| ls.surfels[s].center).collect(),
        gath_start,
        gath,
        rest_force,
        scat_inv,
        probe_start,
        probe,
        mt_start,
        msub_start,
        msub,
        gath_k,
        msub_k,
        rec,
        stats,
    }
}

impl SurfelSetup {
    /// Maille pariétale (rang parmi `wall_cells`) dont chaque surfel prend
    /// u_τ : celle qui reçoit la plus grande part de ses parallélépipèdes
    /// parmi celles où `law` est vrai (loi de paroi), sinon parmi toutes ;
    /// u32::MAX si aucune.
    /// Surfel d'une entrée de `recv` (case 9 s + p, ou cible miroir 9 n + t).
    pub fn slot_surfel(&self, slot: usize) -> usize {
        let ns = self.area.len();
        if slot < 9 * ns {
            return slot / 9;
        }
        let t = (slot - 9 * ns) as u32;
        if t as usize >= self.msub_start.len().saturating_sub(1) {
            return usize::MAX;
        }
        // Dernière paire dont le début des cibles est ≤ t.
        self.mt_start.partition_point(|&v| v <= t).saturating_sub(1) / 9
    }
    pub fn home_cells(&self, law: &[bool]) -> Vec<u32> {
        let ns = self.area.len();
        let mut best = vec![(u32::MAX, -1.0f64, false); ns];
        for r in 0..self.wall_cells.len() {
            for k in 0..18 {
                let (e0, e1) = (self.recv_start[18 * r + k] as usize, self.recv_start[18 * r + k + 1] as usize);
                for &(slot, w) in &self.recv[e0..e1] {
                    let s = self.slot_surfel(slot as usize);
                    if s == usize::MAX {
                        continue;
                    }
                    let (b, bw, bl) = best[s];
                    let l = law[r];
                    // Une maille de la loi de paroi l'emporte toujours.
                    if (l && !bl) || (l == bl && (w as f64) > bw) || b == u32::MAX {
                        best[s] = (r as u32, w as f64, l);
                    }
                }
            }
        }
        best.into_iter().map(|b| b.0).collect()
    }

    /// Octets de ces tables sur le GPU.
    pub fn gpu_bytes(&self) -> usize {
        4 * (self.recv_a.len() + self.recv_start.len() + 2 * self.recv.len())
            + 4 * (self.gath_start.len() + 2 * self.gath.len())
            + self.area.len() * (8 * 16 + 16 + 12 * 4)
            + 4 * (self.probe_start.len() + 3 * self.probe.len())
            + 4 * (self.mt_start.len() + 2 * self.msub_start.len() + 2 * self.msub.len())
            + 8 * (self.gath_k.len() + self.msub_k.len()) + 12 * self.rec.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrice_loi_de_paroi() {
        // Pour des normales quelconques et d'axe : la perturbation n'a ni
        // masse ni quantité de mouvement normale, et donne ΔM tangentiel.
        let ns = [[0.0, 0.0, 1.0], [0.3, -0.5, 0.81], [1.0, 1.0, 0.0], [-0.2, 0.9, -0.1]];
        for n in ns {
            let l = dot(n, n).sqrt();
            let n = n.map(|v| v / l);
            let m = wall_law_matrix(n);
            for dm in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.7, 0.2]] {
                let dn = dot(dm, n);
                let dt = [0, 1, 2].map(|a| dm[a] - dn * n[a]);
                let lam = [0, 1, 2, 3].map(|k| (0..3).map(|a| m[a][k] * dm[a]).sum::<f64>());
                let (mut mass, mut mom) = (0.0, [0.0; 3]);
                for i in 1..19 {
                    let c = cvec(i);
                    let cn = dot(c, n);
                    if cn <= 0.0 {
                        continue;
                    }
                    let d = cn * w19(i) * (lam[0] + lam[1] * c[0] + lam[2] * c[1] + lam[3] * c[2]);
                    mass += d;
                    for a in 0..3 {
                        mom[a] += c[a] * d;
                    }
                }
                assert!(mass.abs() < 1e-12, "masse {mass} pour n = {n:?}");
                for a in 0..3 {
                    assert!((mom[a] - dt[a]).abs() < 1e-10, "n = {n:?}, ΔM = {dm:?} : {mom:?}");
                }
            }
        }
    }

    /// Relevé : pente à la paroi et valeur à PROBE_H exactes pour un profil
    /// u = η (a + d·ξ) + b η², quelle que soit la normale et la place du
    /// surfel dans la maille.
    #[test]
    fn releve_exact() {
        for (c, n) in [([0.3, 0.1, -0.2], [0.0, 0.0, 1.0]), ([0.13, -0.4, 0.27], [0.0, -1.0, 2.0]), ([0.0, 0.0, 0.0], [0.4, 0.5, -0.7])] {
            let l = dot(n, n).sqrt();
            let n = n.map(|v: f64| v / l);
            let mut pts = Vec::new();
            for z in -5..=5 {
                for y in -5..=5 {
                    for x in -5..=5 {
                        let p = [x as f64, y as f64, z as f64];
                        let r = [0, 1, 2].map(|a| p[a] - c[a]);
                        let eta = dot(r, n);
                        if (PROBE_ETA0..=PROBE_ETA1).contains(&eta) && dot(r, r) - eta * eta <= PROBE_R * PROBE_R {
                            pts.push(p);
                        }
                    }
                }
            }
            let w = probe_fit(c, n, &pts).unwrap();
            // Profil : a = 0,7, b = −0,05, pente variable le long de la paroi.
            let u = |p: [f64; 3]| {
                let r = [0, 1, 2].map(|a| p[a] - c[a]);
                let eta = dot(r, n);
                eta * (0.7 + 0.03 * (r[0] - eta * n[0]) - 0.02 * (r[1] - eta * n[1])) - 0.05 * eta * eta
            };
            let a: f64 = pts.iter().zip(&w).map(|(p, w)| w.0 * u(*p)).sum();
            let uh: f64 = pts.iter().zip(&w).map(|(p, w)| w.1 * u(*p)).sum();
            assert!((a - 0.7).abs() < 1e-9 && (uh - (0.7 * PROBE_H - 0.05 * PROBE_H * PROBE_H)).abs() < 1e-9, "n = {n:?} : {a} {uh} ({} nœuds)", pts.len());
        }
    }

    /// Sphère maillée, veine périodique : identité géométrique Dᵢ(x) = V_x et
    /// conservation de la masse par les tables seules (populations au repos
    /// et quelconques).
    #[test]
    fn tables_conservatives() {
        let tris = crate::stl::icosphere(5.3, [12.3, 11.6, 12.9], 3);
        let dims = [26, 25, 26];
        let st = prepare(&tris, dims, [true; 3], false);
        assert!(st.stats.surfels > 100 && st.stats.fallback == 0, "{:?}", st.stats);
        assert!(st.stats.max_mismatch < 1e-9 && st.stats.leak < 1e-9 && st.stats.dropped < 1e-12 && st.stats.over_gathered < 1e-5, "{:?}", st.stats);
        // Normales rentrantes : même découpe après retournement.
        let inv: Vec<Tri> = tris.iter().map(|t| [t[0], t[2], t[1]]).collect();
        let st2 = prepare(&inv, dims, [true; 3], false);
        assert!(st2.wall_cells == st.wall_cells && st2.stats.max_mismatch < 1e-9, "{:?}", st2.stats);
        // Un pas de propagation à populations pseudo-aléatoires : masse V f
        // conservée exactement par rassemblement, rebond et dispersion.
        let ns = dims[0] * dims[1] * dims[2];
        let f = |c: usize, i: usize| 0.05 + 0.01 * (((c * 31 + i * 17) % 23) as f64);
        let mass0: f64 = (0..ns).map(|c| st.vol[c] as f64 * (1..19).map(|i| f(c, i)).sum::<f64>()).sum();
        let nk = st.area.len();
        let mut gout = vec![0.0f64; 9 * nk];
        for k in 0..nk {
            for p in 0..9 {
                let (e0, e1) = (st.gath_start[9 * k + p] as usize, st.gath_start[9 * k + p + 1] as usize);
                let cn = dot(cvec(2 * p + 1), st.normal[k]);
                if cn == 0.0 {
                    continue;
                }
                let i = if cn > 0.0 { 2 * p + 2 } else { 2 * p + 1 };
                let g: f64 = st.gath[e0..e1].iter().map(|&(c, w)| w as f64 * f(c as usize, i)).sum();
                gout[9 * k + p] = g * st.scat_inv[9 * k + p];
            }
        }
        let [nx, ny, _] = dims;
        let mut recv_of = HashMap::new();
        for (r, &c) in st.wall_cells.iter().enumerate() {
            recv_of.insert(c as usize, r);
        }
        let mut mass1 = 0.0;
        for c in 0..ns {
            if st.vol[c] == 0.0 {
                continue;
            }
            let (x, y, z) = ((c % nx) as i32, ((c / nx) % ny) as i32, (c / (nx * ny)) as i32);
            for i in 1..19 {
                let ci = C19[i];
                let (sx, sy, sz) = (x - ci[0], y - ci[1], z - ci[2]);
                let (sx, sy, sz) = (sx.rem_euclid(nx as i32) as usize, sy.rem_euclid(ny as i32) as usize, sz.rem_euclid(dims[2] as i32) as usize);
                let sc = sx + nx * (sy + ny * sz);
                let src = if st.vol[sc] == 0.0 { 0.0 } else { f(sc, i) };
                let v = match recv_of.get(&c) {
                    Some(&r) => {
                        let a = st.recv_a[18 * r + i - 1] as f64;
                        let (e0, e1) = (st.recv_start[18 * r + i - 1] as usize, st.recv_start[18 * r + i] as usize);
                        a * src + st.recv[e0..e1].iter().map(|&(k, w)| w as f64 * gout[k as usize]).sum::<f64>()
                    }
                    None => src,
                };
                mass1 += st.vol[c] as f64 * v;
            }
        }
        assert!((mass1 / mass0 - 1.0).abs() < 2e-6, "masse {mass0} → {mass1}");
    }
}
