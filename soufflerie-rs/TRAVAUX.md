# Liste de travail

Établie le 25 novembre 2026, après la propagation en place. État de
chaque point tenu à jour ici ; le détail des travaux faits va dans le
README (section du sujet, et « Coût de calcul des modifications »).

## Précision (écarts restants avec les logiciels commerciaux)

| # | Travail | État |
| --- | --- | --- |
| 1 | Décollement : loi de paroi avec gradient de pression relevée dans la couche interne, raffinement local de paroi (une dizaine de mailles dans la couche limite) là où le gradient est adverse (bord de fuite, lunette) | en grande partie : divergences à forte incidence corrigées (terme de paroi mobile à ρ du nœud, défaut) ; Cz max juste et convergé en maillage (64 / 128 / ×32 : 1,611 / 1,620 / 1,624 à 17°, Ladson 1,61–1,63 ; 16° à 128 : 1,574), creux de 15° disparu à 128 mailles. Prix : Cx en attaché +10 à 16 % (4° : 0,0181), plaque échange / loi 0,00454 / 0,00401. Reste : aucun reflux moyen à la paroi, chute après le maximum trop douce (18° : 1,51 contre 1,0–1,2). Cause : le plancher du glissement (profil ancré à h) pousse le fluide pariétal quand la couche limite est résolue ; sans plancher l'attaché se dégrade, plancher borné par le nœud : reflux à 19° et décrochage à 20° à 64 mailles mais maximum trop bas et rien à 128 (écarté, patch). Plancher seulement là où β = h (1/ρ) dp/ds / u_τ² ≤ 1 (option `SOUFFLERIE_PLANCHER=beta`) : décrochage convergé en maillage avec reflux (64 / 128 : 19° Cz 1,20 / 1,25, 20° 0,92), mais maximum 7 % sous Ladson (1,50) et 4° Cx +11 % : option, pas défaut. Reste : la couche limite amont trop épaisse (excès de Cx en attaché) qui fait décoller trop tôt dès que la paroi ne la pousse plus |
| 2 | Frottement 2 à 3 fois trop fort en aval du recollement de la marche (ν_t de Spalart–Allmaras) | en cours : source trouvée (mode pair-impair des premiers rangs, paroi sous loi à q ≈ ½, glissement lissé = paroi adhérente pour les fluctuations) et corrigée par défaut : glissement moyen relaxé + fluctuation donnée par la loi (u_n′ − y_n g′) ; marche q = ½ : Re_θ 4 200 (mesure 5 000), x_r 6,30 h au premier nœud (6,26), Cf de la loi 0,0009 / 0,0018 à 10 / 20 h (≈ 0,001 / 0,002) ; plaque et aile inchangées. Écart échange / loi en aval : bilan du premier rang (inertie de la maille pariétale qui accélère, moins la pression), cohérent, la loi d'équilibre l'ignore ; plancher indispensable (plaque, aile), TBLE gp/gpc moins bonne (mode au rang 2). Reste : relèvement du frottement après la bulle trop lent (x_r frottement 10,7 h contre 6,26) ; glissement asservi à l'échange essayé et écarté (juste sur la marche, x_r 7 h ; l'échange d'une maille n'est pas une mesure locale du frottement sur paroi courbe : aile Cz −20 %) ; nouveau diagnostic (après la correction de ρ à la paroi) : le retard du frottement vient du plancher du glissement, qui fait glisser la paroi plus vite que le nœud derrière le recollement ; sans plancher, x_r frottement 8,49 h, Cf 20 h 0,0016, mode éteint, Re_θ 5 373, mais aile 4° Cx +53 % et plaque θ +15 % ; le critère β ne s'applique pas (gradient favorable après 9 h). Reste : un critère local de résolution (h / δ) pour ne garder le plancher que là où la couche limite tient dans h |
| 3 | Corps d'Ahmed : 35° en régime faux (pas de décollement franc à l'arête) ; 25° : Cx 1,2 à 1,3 fois la mesure (culot) | fait (diagnostic) : 35° en bon régime (arêtes vives) ; soubassement freiné par le sol mobile corrigé (sol glissant : 25° Cx 0,391 → 0,335, 35° 0,402 → 0,347 à L = 136, jet de sortie 42,9 m/s contre 42,8). L'excès restant du culot (C_B 0,14 contre 0,07–0,09) et le C_K négatif tiennent au blocage de la veine de 0,4 L (3,3 %) : Cp de la veine −0,08 au droit du culot ; à L = 96, marge 0,6 (1,6 %) : C_B 0,138 → 0,111, extrapolé à blocage nul ≈ 0,095, C_K ≈ 0,05 (≈ 0,02 à L = 136), Cx ≈ 0,31 (≈ 0,295 à L = 136, mesure 0,285). Sillage, paroi du culot, arêtes, k-ε/VLES : C_B à ±0,01. Plancher fixe sous loi en option (`--plancher 1`) : C_K −0,004, culot inchangé. Reste : Ahmed à faible blocage et L ≥ 136 (raffinement local avec sol, ou carte plus grande), voir 13 |
| 4 | Arêtes vives : juger `SOUFFLERIE_ARETE_CONVEXE` sur Ahmed 25° à L = 136 avant de l'activer par défaut | fait : activée par défaut (arêtes de moins de 90° seulement) ; arêtes vives à l'échelle de la loi (pieds exclus) ; Ahmed L = 136 : 25° Cx 0,387, 35° Cx 0,402 (lunette décollée, profils 8 fois mieux suivis) |
| 5 | Surfels : perte à l'arrêt et au bord d'attaque, voxels du bord de fuite non découpés | en partie : mesurée (`AILE_P0` : Cp pariétal max 0,73 contre 1,07 pour Bouzidi, perte de p₀ au bord d'attaque 0,049 contre 0,011 q c) ; cause localisée : efforts intégrés exacts mais répartis à faux, les surfels du nez poussent avec 1,65 q (le fluide est trop freiné devant le nez), ni Spalart–Allmaras, ni le mode pair-impair (ω ≈ 2 : idem à Re = 200), ni la géométrie ; rebond miroir (`SOUFFLERIE_SURFELS_MIROIR=1`, option) : un tiers de la perte en moins, aile Cz/Cx 0,399/0,0432 → 0,414/0,0418, plaque un peu mieux, mais l'écoulement sans modèle de turbulence diverge ; reste la reconstruction linéaire dans les voxels coupés, puis le dédoublement des voxels du bord de fuite |
| 6 | `--raff-auto` : bilan faux | fait : faces du bilan hors des nœuds recopiés (marge repoussée) ; bilan indépendant de la marge à 0,5 % près (`ar4b`) |
| 7 | Bord d'attaque en tronçons (TR-1208) : la mémoire tient, le raccord non | fait : le raccord tient (Cz +5 % au lieu de −23 %), après les corrections du raccord qui coupe la paroi |
| 8 | Branches de sauvegarde `claude/bord-de-fuite-dcd548` (diagnostics te3d, `--decalage-z`) et `claude/valid-decrochage-0f9767` (journaux) : exploiter ou clore | fait : `te3d` et `run3d --decalage-z` repris ; essais de paroi 16384/32768/65536 écartés (bit 16384 réattribué depuis, question du bord de fuite close par son calage) ; journaux bruts du décrochage rangés dans `validation/decrochage/journaux` (résultats déjà dans le README). Les deux branches peuvent être supprimées |

## Vitesse

| # | Travail | Gain attendu |
| --- | --- | --- |
| 9 | Propagation en place, veine boîte : écritures positives chez la voisine mieux groupées | les 11 % perdus ; Ahmed seul (l'aile gagne 2 % en place), cause non trouvée : ni alignement des rangées, ni sol, ni taille des groupes (README, « Vitesses en demi-précision ») |
| 10 | Propagation en place : interpolation des fantômes (2,3 → 3,0 ms) | fait en partie : repli des voisines sans modulo, +1 % (`ailer`, `ar4c3`) ; le reste tient aux écritures dispersées |
| 11 | Collision pariétale (39 % de la bande passante) : listes de liens compactées | écarté : liens compactés ou transposés plus lents (couche ×16 1,84 → 2,44 / 2,00 ms), passe limitée par la latence (patch gardé) |
| 12 | Vitesses en demi-précision | fait, par défaut : +4 à +7 % (Ahmed, aile, aile raffinée, `ar4c3`), −8 octets par maille, résultats dans le bruit des moyennes |

## Validation

| # | Travail |
| --- | --- |
| 13 | Ahmed et aile à plus haute résolution (≈ 66 M mailles possibles), contre les mesures |
| 14 | Cylindre 3D à Re = 3900 et suites aéroacoustiques (voir [EVOLUTIONS.md](EVOLUTIONS.md)) |

## Interface

| # | Travail | État |
| --- | --- | --- |
| 15 | Vérifier à l'écran la barre de progression de la mise en place | fait : vérifiée par capture (préréglage Validation) ; avancement pondéré par la durée estimée de chaque grille, étape aussi au centre de la vue |
| 16 | Rendu directement dans la fenêtre (sans relecture de l'image) | plus long que prévu : la fenêtre tourne sous DirectX 12 (choisi pour la robustesse des pilotes) et le calcul sous Vulkan (DirectX 12 y est 100 fois plus lent) ; deux périphériques ne partagent pas de texture. Il faudrait passer la fenêtre sous Vulkan avec le périphérique du calcul (repli DirectX 12 et relecture sinon), puis rendre dans une texture enregistrée auprès d'egui. Gain : surtout l'image en pleine résolution des grandes fenêtres (plafond actuel 900 pixels de large) |
| 17 | Version Android | abandonnée |
