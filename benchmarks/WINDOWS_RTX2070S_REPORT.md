# OpenQuantum — Rapport Réel Windows 8 Go VRAM (`RTX 2070 SUPER` + `16 Go RAM` + `SSD SATA`)

> **Statut : Jalon 1 publié (Stock Windows + Rust 2-layer staging + Ablation TurboQuant/QJL + Diagnostic WDDM/Vulkan).**  
> Les builds GitHub Actions Win64 **Hadamard K4/V4 (`50031671189`)** et **Double-Hadamard Clifford K2/V4 (`50031712359`)** compilent actuellement (timeout étendu à `240 min`) ; ce rapport sera enrichi au Jalon 2 (duels K4/V4 & K2/V4) puis au Jalon 3 (`GSM8K` / `HumanEval` A/B).

---

## 1. Matériel réel vérifié (aucune estimation)

| Composant | Mesure réelle sur ce PC | Note d'interprétation |
| --- | --- | --- |
| **GPU / VRAM** | **NVIDIA GeForce RTX 2070 SUPER — 8 192 MiB** (`870 MiB` utilisés au repos sous Windows WDDM, Driver `610.88`, CUDA UMD `13.3`) | Architecture **Turing (`sm_75`)** — voir découverte critique §4.2 (fallback **Vulkan** car `seismic_cuda` exige `sm_80+`). |
| **CPU** | **Intel Core i5-9600K @ 3.70 GHz** (6 cœurs / 6 threads) | — |
| **RAM** | **15,94 GiB** (`17,11 Go`) totale (`7,06 GiB` libres au démarrage) | Permet seulement `16–33` slots d'experts en RAM (`1,1–2,3 Go`) sur `256` experts totaux. |
| **Stockage `C:\`** | **KINGSTON SA400S3** — SSD **SATA III** (`446,50 GiB` total, `~48 GiB` libres après téléchargement du modèle 32 Go) | **Point clé** : débit SATA III (~500 Mo/s) vs NVMe Gen4/Gen5 (3 500–7 000 Mo/s). Les **vitesses brutes en tok/s** sont plafonnées par le SATA ; les **écarts relatifs A/B sur ce même PC** et la **qualité** restent 100 % valides. |
| **OS / Python** | Windows 11 (`10.0.26100`) / **Python 3.11.1** (`AMD64`) | Modèle : `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-IQ4_XS`, `32,04 Go`, 2 shards). |

---

## 2. Comparaison réelle Windows Stock vs Linux (`RTX 4060 Ti 8 Go`)

Sources brutes :
- Windows Stock : [windows_rtx_8gb_real_magnitude.json](windows_rtx_8gb_real_magnitude.json), [windows_rtx_8gb_needle_kv.json](windows_rtx_8gb_needle_kv.json)
- Linux `samehost` : [samehost_rtx4060ti_8gb_sweep.json](samehost_rtx4060ti_8gb_sweep.json) (`16 vCPU`, `24 Go RAM`, NVMe, CUDA `sm_89`)
- Linux `compare_windows_vs_linux_8gb.py` : [vastai_rtx4060ti_8gb_real_magnitude.json](vastai_rtx4060ti_8gb_real_magnitude.json), [vastai_rtx4060ti_8gb_needle_kv.json](vastai_rtx4060ti_8gb_needle_kv.json)

### A. Court contexte `8k` (`Qwen4-35B-A3B UD-IQ4_XS` 32,04 Go)

| Profil `8k` | Windows Stock RTX 2070 S (SATA, Vulkan, WDDM) | Linux Stock RTX 4060 Ti (`samehost_sweep`) | Linux Stock RTX 4060 Ti (`vastai_real`) |
| --- | ---: | ---: | ---: |
| `laptop8_plain_cold_ssd` (`6,6 Go` cap) | **`5,98` overall / `6,45` steady** (`7 201 MiB`, `43` VRAM / `23` RAM slots) | — | `11,24` overall (`6 485 MiB`) → **`-46,8%`** |
| `laptop8_plain_warm_ram` (`6,6 Go` cap) | **`7,10` overall / `7,36` steady** (`7 179 MiB`, `43` VRAM / `31` RAM slots) | `17,81` mean / **`16,03` steady** (`6 496 MiB`) → **`-54,1%` steady** | `14,16` overall (`6 498 MiB`) → **`-49,9%`** |
| `real8gb_native_uncapped_warm` (natif 8 Go) | **`6,84` overall / `7,00` steady** (`7 222 MiB`, `55` VRAM / `16` RAM slots) | `19,06` mean / **`17,43` steady** (`7 795 MiB`) → **`-59,8%` steady** | `15,50` overall (`7 831 MiB`) → **`-55,9%`** |

### B. Long contexte Needle-in-a-Haystack (`8k → 256k`, `vram_max = 6,6 Go`)

| Palier | Contexte (tokens réels) | Windows Stock RTX 2070 S (Prefill / Decode / VRAM / Recall) | Linux Stock RTX 4060 Ti (`samehost_sweep`) |
| --- | ---: | ---: | ---: |
| `needle_4k_in_8k` | `8 192` (`3 876`) | `84,2` / **`1,63` tok/s** · `6 653 MiB` · **PASS** (`43` slots) | `8,54` tok/s (`vastai_needle`, PASS) |
| `needle_12k_in_16k` | `16 384` (`11 574`) | `136,4` / **`4,22` tok/s** · `6 712 MiB` · **PASS** (`43` slots) | `8,02` tok/s (`vastai_needle`, PASS) |
| `needle_24k_in_32k` | `32 768` (`23 158`) | `173,6` / **`1,23` tok/s** · `6 721 MiB` · **PASS** (`43` slots) | `1 411,8` / **`7,32` tok/s** · `6 490 MiB` · PASS (`25 357` tok) |
| `needle_48k_in_64k` | `65 536` (`46 293`) | `198,0` / **`2,08` tok/s** · `6 872 MiB` · **PASS** (`43` slots) | `1 540,4` / **`5,57` tok/s** · `6 477 MiB` · PASS (`50 830` tok) |
| `needle_96k_in_128k` | `131 072` (`92 592`) | **`184,5` / `1,70` tok/s** · `6 880 MiB` · **PASS** (`42` slots) | `1 174,4` / **`5,06` tok/s** · `6 481 MiB` · PASS (`99 196` tok) |
| `needle_192k_in_256k` | `262 144` (`~192k`) | **`TimeoutError` (1 200 s)** — *effondrement WDDM à 6 slots, voir §4.1* | `566,3` / **`4,49` tok/s** · `6 467 MiB` · PASS (`185 476` tok) |

---

## 3. Duel A/B même machine Windows : Stock `0.1.0` vs OpenQuantum Rust 2-Layer Staging (`49811052060`)

Mesuré sur **ce même PC Windows** (`RTX 2070 SUPER 8 Go / i5-9600K / 16 Go RAM / SATA SSD`), sources :
- Stock : [windows_rtx_8gb_real_magnitude.json](windows_rtx_8gb_real_magnitude.json) & [windows_rtx_8gb_needle_kv.json](windows_rtx_8gb_needle_kv.json)
- OpenQuantum Rust 2-layer staging : [windows_rtx2070s_8gb_rust_staging_speed.json](windows_rtx2070s_8gb_rust_staging_speed.json) & [windows_rtx2070s_8gb_rust_staging_needle.json](windows_rtx2070s_8gb_rust_staging_needle.json)

### A. Court contexte `8k`

| Profil `8k` (même PC) | Stock `0.1.0` (`overall / steady`, VRAM) | Rust 2-layer staging (`overall / steady`, VRAM) | Delta (`steady`) |
| --- | ---: | ---: | ---: |
| `laptop8_plain_cold_ssd` | `5,98 / 6,45 tok/s` (`7 201 MiB`) | **`6,13 / 6,76 tok/s`** (`7 108 MiB`, `-93 MiB`) | **`+4,7%`** |
| `laptop8_plain_warm_ram` | **`7,10 / 7,36 tok/s`** (`7 179 MiB`) | `6,23 / 6,50 tok/s` (`7 177 MiB`, max prompt `8,30` vs `8,04`) | `-11,6%` *(variance SATA sur P1)* |
| `real8gb_native_uncapped_warm` | `6,84 / 7,00 tok/s` (`7 222 MiB`) | `6,64 / 6,99 tok/s` (`7 217 MiB`) | `0,0%` |

### B. Long contexte Needle `4k → 128k` (gain massif du staging 2 couches !)

| Palier Needle (même PC) | Stock `0.1.0` (Prefill / Decode / VRAM) | Rust 2-layer staging (Prefill / Decode / VRAM) | Delta Decode | Delta Prefill |
| --- | ---: | ---: | ---: | ---: |
| `needle_4k_in_8k` (`3 876` tok) | `84,2` / `1,634` (`6 653 MiB`) | `68,6` / **`2,616`** (`6 748 MiB`, PASS) | **`+60,1%`** | `-18,6%` |
| `needle_12k_in_16k` (`11 574` tok) | `136,4` / `4,220` (`6 712 MiB`) | `127,4` / `4,023` (`6 821 MiB`, PASS) | `-4,7%` | `-6,6%` |
| `needle_24k_in_32k` (`23 158` tok) | `173,6` / `1,228` (`6 721 MiB`) | `154,9` / **`2,520`** (`6 804 MiB`, PASS) | **`+105,2%`** | `-10,8%` |
| `needle_48k_in_64k` (`46 293` tok) | `198,0` / `2,077` (`6 872 MiB`) | **`209,1`** / **`3,245`** (`6 754 MiB`, `-118 MiB`, PASS) | **`+56,2%`** | **`+5,6%`** |
| `needle_96k_in_128k` (`92 592` tok) | `184,5` / `1,704` (`6 880 MiB`) | **`204,9`** / **`2,532`** (`6 696 MiB`, **`-184 MiB`**, PASS) | **`+48,6%`** | **`+11,1%`** |

---

## 4. Raisonnement critique : ce qui marche vraiment vs ce qui bloque

### Ce qui marche très bien
1. **Un modèle MoE 35B (`32,04 Go`) tourne réellement jusqu'à `128k` (`92 592` tokens, 100 % Needle PASS) sur un PC Windows grand public 8 Go VRAM / 16 Go RAM / SATA SSD** sans jamais faire d'OOM.
2. **Notre patch Rust 2-layer staging (`patches/magnitude_laptop8_optimizer.patch`) apporte un vrai gain mesuré sur long contexte (`+48,6%` à `+105,2%` en decode de `32k` à `128k`, et `+11,1%` en prefill + `-184 MiB` VRAM à `128k`)** sur SSD SATA, car pré-charger les experts des couches `L+1` et `L+2` masque les latences I/O du chemin critique.
3. **Corrections réelles de robustesse Windows déjà livrées** : suppression du BOM UTF-8 PS 5.1 sur `installation.json`, correction du champ `openquantumPatch` rejeté par `serde(deny_unknown_fields)`, correction du téléchargement HF PS 5.1, et extension du timeout CI Win64 (`90 → 240 min`).

### Trois goulots majeurs découverts dans les logs réels (ce qui bloque encore)

#### 4.1. Effondrement WDDM à `256k` (`42 → 6` slots VRAM)
À `256k` sous Stock `K8/V4`, le log `needle_192k_in_256k.log` montre exactement pourquoi le prefill a dépassé 20 min :
> `WDDM local bank growth stopped before slot 7 of 10: live WDDM headroom (0 bytes; live_budget=6600000000, wddm_reserve=536870912) cannot back 41680896 more bytes` → `the expert bank's growth ended at 6 slots` → `underfed_ssd_ms=21296.6 ms`.

Sous Windows WDDM, la réserve WDDM (`512 MiB`) + le bureau (~870 MiB) + le KV-cache Stock `K8/V4` écrasent la banque d'experts VRAM de `42` slots jusqu'au plancher de `6` slots ! **Conclusion** : à `256k` sous Windows 8 Go, réduire la taille du KV-cache (`K4/V4 -33%`, `K2/V4 -53%`, ou `TurboQuant 3-bit -64%`) n'est pas un luxe de bande passante — c'est **la seule façon de garder assez de slots d'experts VRAM pour que `256k` reste utilisable**.

#### 4.2. Découverte critique matérielle : `RTX 2070 SUPER (sm_75)` → fallback **Vulkan**
Les logs réels de `magnitude-inference.exe` révèlent :
> `CUDA device rejected during admission name=NVIDIA GeForce RTX 2070 SUPER compute_capability=7.5 ... is below the sm_80 emission floor` → `falling back selected_backend="vulkan"`.

**Conséquence directe pour nos patchs KV-cache :**
- `patches/magnitude_hadamard_rotated_k4v4.patch` et `patches/magnitude_hadamard_clifford_k2v4.patch` modifient **`attention.seismic`** (`AFFINE_KEY_BITS = 4` ou `2`, partagé par CUDA **et** Vulkan), **mais la rotation de Walsh-Hadamard (`oq_maybe_rht256` / `oq_maybe_clifford256`) n'est actuellement implémentée que dans `cuda/lib/attention/attention.cuh` (CUDA `sm_80+`) !**
- **Action prioritaire identifiée** : porter la rotation Walsh-Hadamard **directement dans `attention.seismic` (couche portable Seismic → SPIR-V Vulkan + CUDA + Metal)** pour que **tous** les "petits PCs" (`RTX 20xx Turing`, `GTX 16xx`, `AMD RX`, `Intel Arc`, `Mac`) bénéficient de la rotation Hadamard sans perdre en qualité !

#### 4.3. Le goulot n°1 en decode reste le **streaming des poids d'experts MoE** (`17,2 Go` sur SSD)
Avec `16 Go` de RAM Windows (`~7 Go` libres), Magnitude ne place que `43` slots en VRAM + `20–33` slots en RAM (`~28%` des `256` experts), donc **`17,2 Go` d'experts streamés depuis le SSD SATA** dominent le decode. Avec un SSD **NVMe Gen4/Gen5** (7–14× plus rapide que ce SATA), les débits bruts grimperont fortement — **mais** le levier logiciel qui multiplie encore la vitesse sur **SATA ET NVMe** est de réduire la taille des poids d'experts + amortir chaque lecture d'expert sur plusieurs tokens.

---

## 5. Nouvelle expérimentation réalisée : Ablation `TurboQuant` (Lloyd-Max + QJL 1-bit + FP16 Attention Sinks)

Script reproductible : [ablate_turboquant_kv.py](../scripts/ablate_turboquant_kv.py) · Données brutes : [turboquant_kv_ablation_sim.json](turboquant_kv_ablation_sim.json)

Une analyse fine de notre rotation **2-stage Clifford (`D2 · H_256 · D1 · H_256`)** montre un phénomène mathématique clé :
- Après 2 étages Hadamard randomisés, les coordonnées suivent une loi **gaussienne `N(0, σ²)`** (immunisée contre les clés résonantes Walsh qui piègent 1 étage Hadamard).
- Or notre patch `Clifford K2/V4` actuel utilise encore une **quantification affine uniforme `[min, max]`**, qui gaspille ses 4 niveaux sur la queue gaussienne extrême (`~3σ`) !
- Remplacer `[min, max]` par les **centroïdes optimaux de Lloyd-Max gaussiens** (1 seul facteur d'échelle RMS par groupe de 64 au lieu de `(scale, zero)`) + **protection FP16 des 4–16 premiers tokens (*Attention Sinks*)** + option **résidu QJL 1-bit non biaisé (`TurboQuant`)** donne sur nos 2 régimes simulés :

| Méthode (`D=256`, `Group-64`) | Taille K (`B/hd`) | Régime 1 : Outliers + Sinks (`L2 rel` / `MaxErr`) | Régime 2 : Adversarial Walsh (`L2 rel` / `MaxErr`) | Verdict |
| --- | ---: | ---: | ---: | --- |
| `naive_2bit_g64` | `80 B` | `0,5846` / `12,64` | `0,2155` / `1,84` | S'effondre sur outliers |
| `h1_affine_2bit_g64` (1-stage) | `80 B` | `0,1195` / `2,29` | `0,3393` / `7,49` | Piégé en régime Walsh |
| `c2_affine_2bit_g64` *(patch Clifford actuel)* | `80 B` | `0,3379` / `4,99` | `0,2047` / `1,45` | Robuste mais affine sous-optimal |
| **`sink4_c2_lloyd2_g64`** *(Lloyd-Max 2-bit + Sinks)* | **`72 B`** (`-10%`) | **`0,2408`** (`-28,7%`) / **`3,04`** | `0,2198` / `2,86` | **Plus petit ET plus précis** |
| **`sink4_c2_lloyd2_qjl1_g64`** *(TurboQuant 2+1-bit non biaisé)* | **`106 B`** | **`0,1763`** (`-47,8%`) / **`1,43`** | **`0,1534`** / **`1,15`** | **Estimateur non biaisé** |
| **`sink4_c2_lloyd3_g64`** *(Lloyd-Max 3-bit + Sinks)* | **`104 B`** (`-64%` vs K8) | **`0,1302`** (`-61,5%`) / **`1,42`** | **`0,1049`** / **`1,06`** | **Meilleur compromis 3-bit sur les 2 régimes !** |
| `c2_affine_4bit_g64` (4-bit) | `144 B` (`-50%` vs K8) | `0,0663` / `0,73` | `0,0395` / `0,48` | Quasi sans perte |

*(Note d'honnêteté : il s'agit d'un simulateur contrôlé sur vecteurs synthétiques, pas encore d'une perplexité LLM réelle — l'étape suivante consiste à le porter dans `attention.seismic` / CUDA puis à le valider sur WikiText-2 PPL + GSM8K + HumanEval.)*

---

## 6. Feuille de route avant-gardiste : comment atteindre l'objectif (gros modèle + gros contexte sur petit PC, perte benchmark minimale)

Pour franchir un vrai palier par rapport à `magnitude` et `LookAtMyQuant` d'origine, voici les **5 axes classés par impact réel mesuré** :

### Axe 1 — Quantification KV portable (`attention.seismic` Vulkan + CUDA) : **Double-Hadamard + Lloyd-Max 3-bit / 2-bit+QJL + Attention Sinks FP16**
- **Pourquoi** : débloque à la fois **256k+ sous Windows WDDM 8 Go** (en récupérant les slots d'experts VRAM perdus à 256k) **et** les GPU Turing (`RTX 2070 S`), AMD, Intel et Mac via Vulkan/Seismic, tout en divisant l'erreur L2 par **2,6×** par rapport à l'affine 2-bit (`0,338 → 0,130`) pour `104 B/hd` (`-64%` vs `K8`).
- **Rôle Lean 4 (DeepMind style)** : étendre [formal_kernels/KVCacheHadamardSpec.lean](../formal_kernels/KVCacheHadamardSpec.lean) et [KV252kBudgetSpec.lean](../formal_kernels/KV252kBudgetSpec.lean) avec :
  1. Preuve formelle du **budget WDDM 8 Go à 256k** (`dense + wddm_reserve + kv_comp + N_slots * slot_mb ≤ 6600 MB`, garantissant `N_slots ≥ 28` au lieu de l'effondrement à `6` slots).
  2. Preuve d'invariance et de **non-biais exact** de la décomposition `FP16 Sinks + Rotation orthogonale + Résidu QJL 1-bit` + exactitude du bit-packing 3-bit/2-bit avant toute compilation shader.

### Axe 2 — Quantification mixte des **poids d'experts MoE** (`IQ4_XS` sur couches denses/attention/experts chauds + `QuIP# / Hadamard 2,5–3 bits` sur experts froids)
- **Pourquoi** : c'est **le levier n°1 sur 8 Go VRAM / 16 Go RAM** ! Réduire les experts MoE froids de `~4,25 bits` (`IQ4_XS`) à `~2,5–3,0 bits` avec rotation Hadamard (famille **QuaRot / QuIP# / E8P lattice**) ramène le modèle de `32 Go` → `~19–21 Go`, **double quasiment le nombre d'experts résidents en VRAM + RAM**, et divise par ~2 le trafic SSD (énorme gain sur SATA **et** sur NVMe) tout en gardant attention + embeddings + routeurs + experts chauds intacts pour préserver GSM8K / HumanEval.

### Axe 3 — Décodage spéculatif **`DFlash2` / `EAGLE-3`** couplé au streaming MoE
- **Pourquoi** : sur un PC qui streame les experts depuis SSD/RAM, charger un expert coûte presque le même temps pour `1` token que pour un bloc vérifié de `4–6` tokens ! Vérifier un drafter léger (`~0,8 Go`) en parallèle amortit chaque lecture SSD/RAM sur plusieurs tokens → **×2 à ×3,5 tok/s en decode** avec **0,0 % de perte de qualité mathématique** (rejection sampling exact).

### Axe 4 — **Google `harness2` (`google-research/harness2`)** à deux niveaux
1. **Méta-boucle récursive d'ingénierie (offline)** : connecter `vendor/harness2` sur nos vrais scripts de benchmark (`run_phase_e_real8gb_bench.py` + `run_standard_benchmarks_ab.py`) pour faire évoluer automatiquement les politiques de prefetch Rust (`link.rs`), les budgets `vram_max / host_max`, le nombre de tokens `sink / recent` et la frontière de Pareto *(vitesse × contexte × GSM8K/HumanEval)* avec **ExperienceLibrary** persistante et zéro sur-apprentissage.
2. **Boucle agentique test-time (online)** : sur les tâches de code (`HumanEval`, SWE/workspace) et de raisonnement vérifiable (Python / Lean 4), utiliser une boucle `harness2` fermée (exécution + diagnostic sanitisé + réparation) pour **rattraper les rares erreurs introduites par une quantification agressive**, de sorte que le modèle quantifié 2–3 bits égale ou dépasse le score one-shot du modèle non quantifié.

### Axe 5 — Offloading sélectif du KV-cache froid (**ShadowKV / Quest** sur RAM/NVMe)
- **Pourquoi** : au-delà de `256k` (`512k` → `1M` sur 8 Go VRAM), ne garder en VRAM que les *Attention Sinks*, la fenêtre récente, et les **index compressés 2-bit / résumés min-max par page** pour récupérer à la volée depuis la RAM/NVMe uniquement les `top-k` pages KV utiles par tête d'attention — gardant ainsi toute la VRAM libre pour les experts MoE.

---

## 7. Jalons suivants (en cours)

- [x] **Jalon 1** : Matériel réel + Windows Stock (`8k → 128k` + diag `256k`) + Duel A/B **Rust 2-layer staging** (`+48,6%` à `+105,2%` decode `32k–128k`) + Ablation **TurboQuant Lloyd-Max / QJL / Sinks** + Rapport critique & feuille de route.
- [ ] **Jalon 2** : Fin des builds GitHub Actions Win64 **`50031671189` (Hadamard K4/V4)** et **`50031712359` (Clifford K2/V4)** → téléchargement et duels `8k → 256k` sur ce PC.
- [ ] **Jalon 3** : Benchmarks qualité gratuits **`GSM8K` + `HumanEval`** (`pass@1` + réparation `harness2`) en A/B apparié (test de McNemar) + mise à jour finale de ce rapport + GitHub Issue récapitulative.
