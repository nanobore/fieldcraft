# Electric conduction and electrophoresis

FieldCraft solves steady ohmic electric conduction and steady or transient multi-species
electrophoresis (ion, dye, DNA and protein migration in free solution, agarose, native PAGE and
SDS-PAGE gels) in 2D and 3D meshes.

## Governing equations (Tier 1: dilute / supported-electrolyte electrophoresis)

### 1. Ohmic electric conduction (`electric_conduction`)

Given isotropic or orthotropic electrical conductivity $\boldsymbol{\sigma}$ ($\text{S/m}$),
the electric potential $\phi$ ($\text{V}$) satisfies steady charge conservation:

$$-\nabla \cdot (\boldsymbol{\sigma} \nabla \phi) = 0$$

with prescribed electrode potentials $\phi = \bar{\phi}$ (`electric_potential` boundary condition)
and prescribed inward normal current density $-\boldsymbol{\sigma}\nabla\phi \cdot \mathbf{n} = J_n$
(`current_density` load; insulating walls have $J_n = 0$ naturally).

From $\phi$, the solver evaluates:

- Electric field: $\mathbf{E} = -\nabla \phi$ ($\text{V/m}$)
- Current density: $\mathbf{J} = \boldsymbol{\sigma}\mathbf{E}$ ($\text{A/m}^2$)
- Volumetric Joule heating: $Q = \mathbf{J} \cdot \mathbf{E}$ ($\text{W/m}^3$)
- Electrode currents $I_k$ ($\text{A}$) and total dissipated power $P = \int_\Omega Q\,\mathrm{d}\Omega$ ($\text{W}$)

### 2. Multi-species electromigration and diffusion (`electrophoresis`)

In a supported running buffer (excess background electrolyte compared with sample analytes),
each species $i$ evolves independently in the electric field $\mathbf{E}$ according to the
advection–diffusion equation:

$$\frac{\partial c_i}{\partial t} + \nabla \cdot \bigl(\mathbf{v}_i c_i - D_i \nabla c_i\bigr) = 0, \qquad \mathbf{v}_i = \bigl(\mu_i(|\mathbf{E}|) + \mu_{\mathrm{eof}}\bigr)\mathbf{E}$$

where:

- $c_i$ is the species concentration,
- $\mu_i(|\mathbf{E}|)$ is the signed electrophoretic mobility ($\text{m}^2/(\text{V}\cdot\text{s})$; negative for anions, DNA and SDS–protein complexes, which migrate toward the positive anode),
- $\mu_{\mathrm{eof}}$ is the medium's electroosmotic mobility ($\text{m}^2/(\text{V}\cdot\text{s})$; positive toward the cathode),
- $D_i > 0$ is the molecular diffusivity ($\text{m}^2/\text{s}$).

Boundary conditions are zero normal flux on insulating gel walls (natural), optional prescribed
nodal concentration (`concentration` boundary condition), optional inward normal flux
(`species_flux` load), and **open advective outflow** (`species_outflow` boundary condition):

$$-D_i \nabla c_i \cdot \mathbf{n} = 0, \qquad \mathbf{J}_i \cdot \mathbf{n} = \max(\mathbf{v}_i \cdot \mathbf{n},\, 0)\, c_i \quad \text{on } \Gamma_{\mathrm{out}}.$$

On a `species_outflow` boundary, migrating bands exit the channel cleanly instead of piling up
against a zero-flux wall; `solve.electrophoresis` records the instantaneous eluted flux history
and cumulative `total_eluted` for each species so $\int_\Omega c_i(T)\,\mathrm{d}\Omega + M_{i,\mathrm{eluted}}(T) = \int_\Omega c_i(0)\,\mathrm{d}\Omega$.

## Tier 2: Coupled Nernst–Planck, electroneutrality and weak-buffer isotachophoresis

Setting `coupling` on an `electrophoresis` step turns on self-consistent nonlinear Picard
coupling between the local ionic composition and the electric field:

### 1. Strong-electrolyte electroneutral Nernst–Planck (`electroneutral`)

Charge conservation with concentration-dependent ionic conductivity and liquid-junction
diffusion current (Newman & Thomas-Alyea 2004):

$$-\nabla \cdot \bigl(\sigma(\mathbf{c})\,\nabla\phi\bigr) = \nabla \cdot \Bigl(F \sum_i z_i D_i \nabla c_i\Bigr), \qquad \sigma(\mathbf{c}) = \sigma_{\mathrm{bg}} + F \sum_i |z_i \mu_i|\, c_i.$$

An optional `counter_ion` species can be solved algebraically from exact local electroneutrality
$\sum_i z_i c_i = 0$. This reproduces the closed-form Planck–Henderson liquid-junction potential
and the Kohlrausch Regulating Function (Kohlrausch 1897) across moving strong-electrolyte
isotachophoresis (ITP) boundaries.

### 2. Weak-acid / weak-base buffer equilibria (`buffer_equilibrium`)

Each species carries an `acid_base` law (`strong`, `weak_acid { pka }`, or `weak_base { pka }`)
with Henderson–Hasselbalch ionized fraction $\alpha_i(\mathrm{pH})$ (Saville & Palusinski 1986;
Bercovici et al. 2009). At every node, local electroneutrality including water auto-ionization
($K_w = 10^{-14}\,\text{M}^2$ at 25 °C) determines the local $\mathrm{pH}$ uniquely via
safeguarded Newton–bisection:

$$[\mathrm{H}^+] - [\mathrm{OH}^-] + \sum_i z_i \alpha_i(\mathrm{pH})\, c_i = 0.$$

The effective species mobility $\mu_i^{\mathrm{eff}} = \alpha_i(\mathrm{pH})\,\mu_i$ and
conductivity $\sigma(\mathbf{c}, \mathrm{pH})$ update self-consistently at every Picard
iteration, reproducing discontinuous Laemmli and weak-buffer ITP pH jumps, electric-field
amplification, and peak-mode stacking of diffuse DNA bands. Step interfaces are initialized with
`initial: {"type": "interface", "axis": 0, "position": ..., "width": ..., "left": ..., "right": ...}`.

### 3. Coupled Joule heating (`thermal_coupling`, Tier 2c)

Setting `thermal_coupling` on an `electrophoresis` step couples ohmic Joule dissipation
$Q = \sigma(\mathbf{c}, T)\,|\nabla\phi|^2$ into heat conduction
(Knox & McCormack 1994; Erickson et al. 2003; Tang et al. 2004):

$$-\nabla \cdot (k \nabla T) = \sigma(\mathbf{c}, T)\,|\nabla\phi|^2 \quad \text{(quasi-steady, default)}$$

with Walden temperature feedback on buffer conductivity, ionic mobility and diffusivity:

$$\sigma(T) = \sigma(T_{\mathrm{ref}})\bigl[1 + \alpha_T (T - T_{\mathrm{ref}})\bigr], \qquad \mu_i(T) = \mu_i(T_{\mathrm{ref}})\bigl[1 + \alpha_T (T - T_{\mathrm{ref}})\bigr], \qquad D_i(T) = D_i(T_{\mathrm{ref}})\frac{T}{T_{\mathrm{ref}}}\bigl[1 + \alpha_T (T - T_{\mathrm{ref}})\bigr]$$

where $\alpha_T \approx 0.02\,\mathrm{K}^{-1}$ (aqueous viscosity temperature coefficient,
`conductivity_temp_coeff` / `mobility_temp_coeff`, clamped safely above $0.1$). Standard thermal boundary conditions (`temperature`)
and loads (`convection`, `surface_flux`, `heat_source`) may be added directly to the
electrophoresis step; on finite-depth 2D planar channels (`plane_stress` / `plane_strain` of depth $d$),
setting `surface_film` ($h_{\mathrm{tb}} = h_{\mathrm{top}} + h_{\mathrm{bottom}}$) and `surface_sink` ($T_\infty$) adds
2.5D out-of-plane top/bottom plate convective cooling:

$$-\nabla \cdot (k\,d\,\nabla T) + h_{\mathrm{tb}}(T - T_\infty) = d\,\sigma(\mathbf{c}, T)\,|\nabla\phi|^2.$$

The solver reports `temperature_range`, `max_temperature_rise`, nodal
`Field::Temperature` contours/probes, and reproduces parabolic center-to-wall temperature
gradients and thermal band bowing ("smiling").

## 2D planar (finite-depth / unit-depth), 2D axisymmetric, 3D slicing and SVG import

To accelerate microfluidic chip and capillary simulations by 10–50× compared with full 3D meshes:

- **2D finite-depth & unit-depth channels:** mesh a 2D profile (`quad4`, `quad8`, `tri3`, `tri6`) with `mesh.planar` and assign a `plane_stress` or `plane_strain` section with out-of-plane `thickness` $d$ (or `thickness = 1` for per-unit-depth infinite projection). All area integrals, currents, Joule power, elution fluxes, and edge convection scale by $d$.
- **2D axisymmetric capillaries:** assign an `axisymmetric` section ($x = r \ge 0$, $y = z$); all volume and edge integrals automatically weight by $2\pi r\,\mathrm{d}r\,\mathrm{d}z$.
- **Slice any 3D CAD body into 2D:** `mesh.planar` accepts `{"body": "...", "datum": "MidPlane"}` (any datum plane orientation) or `{"body": "...", "face": "..."}` (any planar face orientation), projecting the cross-section into XY, preserving 3D CAD face names as 2D edge tags, and reporting the body's inferred out-of-plane `thickness`.
- **Import 2D SVG drawings / paths:** `mesh.planar` accepts `{"svg": "<svg>…</svg>" | "M … A … Z"}` or `{"svg_path": "chip.svg"}` (`M/L/H/V/C/S/Q/T/A/Z` paths, polygons, rects, circles).

## Geometry-agnostic sample placement and pre-solve preview

In addition to coordinate-based `gaussian`, `box`, `interface`, `set`, and `uniform` initial
concentrations, FieldCraft provides four geometry-independent initializations that adapt
automatically to curved, bent, or freshly imported CAD channels:

- `distance_band` and `distance_interface`: evaluate exact mesh-geodesic Dijkstra distance
  $s(\mathbf{x})$ from any boundary set (e.g. `cathode`), placing a Gaussian band at geodesic
  `distance` (width `sigma`) or a smooth `tanh` step interface at `distance` (half-width
  `width`) along curved channels without editing coordinates.
- `potential_band` and `potential_interface`: solve the steady electric potential $\phi$ first
  and place bands or interfaces along normalized equipotentials
  $\tilde{\phi} = (\phi - \phi_{\min})/(\phi_{\max} - \phi_{\min}) \in [0, 1]$ (`fraction`,
  `width`), conformal to streamlines and corners.
- `model.electrophoresis.preview`: evaluates $t = 0$ species concentrations (including geodesic
  and equipotential ICs), initial $\phi$, and Tier 2 $\mathrm{pH}$ / conductivity / temperature
  instantly on the current mesh without running time steps, displaying the setup contour in the
  viewport alongside BC/load glyphs (`electric_potential`, `concentration`, `species_outflow`,
  `current_density`, `species_flux`).

## Separation metrics, virtual detectors, assay templates and batch sweeps

- **Separation metrics:** `solve.electrophoresis` computes per-species `initial_peak_concentration`,
  `enrichment_factor`, `compression_ratio` ($\sigma_0 / \sigma_1$), theoretical plate count
  $N = (\Delta x / \sigma_1)^2$, all adjacent pairwise spatial resolutions
  $R_s = |\bar{x}_a - \bar{x}_b| / (2(\sigma_a + \sigma_b))$, and the bottleneck `min_resolution`.
- **Virtual detectors (electropherograms):** adding `detectors` (`point`, `set`, or `plane`) to an
  electrophoresis step records time-series $c_i(t)$ at each detector and computes peak retention
  time $t_R$, peak height, temporal spread $\sigma_t$, integrated peak area, and pairwise temporal
  resolution $R_{s,t} = |t_{R,a} - t_{R,b}| / (2(\sigma_{t,a} + \sigma_{t,b}))$.
- **Reusable assay templates:** `model.electrophoresis.assay.export` extracts a geometry-free
  `AssayTemplate` JSON (buffer, gel, species, coupling, thermal coupling, detectors, voltage, and
  cathode/anode reservoir BCs) from a step; `model.electrophoresis.assay.apply` stamps that exact
  assay onto any new geometry with named `gel`, `cathode`, and `anode` sets.
- **Batch parameter and geometry sweeps:** `solve.sweep` (and `fieldcraft-cli sweep <spec.json>
  [--out FILE.csv]`) sweeps a Cartesian grid or explicit list of geometries, voltages, gel
  percentages, temperatures, end times, and arbitrary BC values, emitting deterministic JSON and
  RFC-4180 CSV trend tables.

## Numerical method

- **Electric conduction** uses standard continuous Galerkin finite elements (2D `tri3`, `tri6`,
  `quad4`, `quad8`; 3D `tet4`, `tet10`, `hex8`, `hex20`, `wedge6`) and FieldCraft's sparse
  symmetric direct solver.
- **Species transport** uses Streamline-Upwind Petrov–Galerkin (SUPG) stabilization (Brooks &
  Hughes 1982; Codina 1998) in conservative divergence form with upwinded advective outflow
  boundary integrals to prevent spurious oscillations at the high element Péclet numbers typical
  of macromolecular electrophoresis ($D \sim 10^{-12}\text{–}10^{-11}\,\text{m}^2/\text{s}$),
  combined with $\theta$-method time integration.
- **Nonsymmetric linear systems** are solved deterministically with right-preconditioned
  restarted GMRES($m$) and ILU(0) preconditioning (Saad & Schultz 1986; Saad 2003).
- **Coupled Tier 2 steps** iterate under-relaxed Picard sweeps (`nonlinear: {max_iterations,
  tolerance, relaxation}`) at each time step until both potential and species concentrations
  converge.

## Built-in buffers, gels, ions, ladders and samples

Run `model.electrophoresis.buffers` to inspect all built-in presets:

- **Buffers (25 °C):** `1x-TAE`, `1x-TBE`, `0.5x-TBE`, `1x-TG` (Tris–Glycine native PAGE),
  `1x-TGS` (Tris–Glycine–SDS), `1x-SB` (Sodium Borate), `1x-PBS`.
- **Gel matrices:** `free_solution`, `agarose` (`% w/v`), `page` (`%T`, `%C`), `sds_page` (`%T`, `%C`).
- **Mobility laws:**
  - `constant`: fixed $\mu$ (small ions, tracking dyes, free-solution analytes).
  - `ferguson_ogston`: $\mu = \mu_0 \cdot 10^{-K_R T}$ (Ferguson 1964; Rodbard & Chrambach 1970).
  - `dna_agarose`: dsDNA Ogston–biased reptation crossover with wormlike-chain $R_g(\text{bp})$
    and agarose pore radius $a(C)$ (Stellwagen et al. 1997; Viovy 2000).
  - `dna_page`: dsDNA Ferguson sieving in native polyacrylamide (Stellwagen 1983).
  - `sds_page_protein`: SDS–polypeptide Ferguson sieving by molecular mass in kDa
    (Shapiro et al. 1967; Rodbard & Chrambach 1970).
- **Ions and dyes:** Tris⁺ ($\text{p}K_a = 8.06$), Bis-Tris⁺ ($\text{p}K_a = 6.46$), Borate⁻ ($\text{p}K_a = 9.24$),
  Acetate⁻ ($\text{p}K_a = 4.76$), Glycinate⁻ ($\text{p}K_a = 9.78$), HEPES⁻ ($\text{p}K_a = 7.55$),
  MOPS⁻ ($\text{p}K_a = 7.20$), Cl⁻, Na⁺, K⁺, SDS⁻, EDTA, Bromophenol Blue, Xylene Cyanol
  (Hirokawa et al. 1983; Hachmann & Amshey 2005), with Nernst–Einstein diffusivities.
- **Standard ladders:** `dna-100bp` (100–1500 bp), `dna-1kb` (250–10000 bp),
  `protein-sds-page` (15–130 kDa).
- **Built-in CAD-backed samples:**
  - `dna-ladder`: 60 × 8 × 4 mm 1% agarose channel (`AgaroseChannel`), structured all-hex mesh
    seeded to 0.5 mm along the electrophoresis axis (120 × 4 × 2 = 960 hex8), 1× TAE at 30 V with
    open anode outflow (`anode_out`) so lengthening `end_time` (e.g. to 3400 s) elutes fast
    bands cleanly.
  - `dna-itp`: 60 × 8 × 4 mm 1% agarose channel (`AgaroseChannel`), structured all-hex mesh
    seeded to 0.5 mm along the electrophoresis axis (120 × 4 × 2 = 960 hex8), discontinuous
    weak-buffer Tris–HCl (LE) / Tris–Glycine (TE) at 120 V stacking three initially diffuse dsDNA
    bands (100, 500, 1500 bp) onto the moving pH and conductivity boundary.
  - `dna-bend-2d`: four side-by-side 2D finite-depth (2 mm) concentric 90° 1% agarose / 1× TAE
    bends (2 mm centerline radius, constant channel widths 0.5, 1.0, 1.5, and 2.0 mm with matching
    concentric inner/outer radii, 50 µm `quad4` mesh), injecting sharp ~0.18 mm 100 bp and 1000 bp
    DNA bands from the top cathode to compare racetrack skew and electropherogram broadening.
  - `dna-bend-pinch-2d`: four 2 mm wide, 2 mm out-of-plane depth concentric 90° bends (3 mm outer
    radius, smooth 1 mm baseline inner radius) with linear inner-wall ramps pinching the bend width
    to 2.0 (unpinched), 1.5, 1.0, and 0.5 mm, showing how tapering the inner corner compensates
    racetrack dispersion and restores baseline separation.

## Commands

- `model.electrophoresis.buffers` — list built-in buffers, ions (with `acid_base` $\text{p}K_a$), dyes and ladders.
- `model.material.gel` — create a gel/buffer material with cited conductivity, EOF and thermal properties.
- `model.electrophoresis.ladder` — create a ready-to-solve electrophoresis step populated with a DNA or protein ladder (with optional `thermal_coupling` and `detectors`).
- `model.electrophoresis.preview` — instant $t = 0$ concentration/potential/pH/temperature preview contour on the current mesh.
- `model.electrophoresis.assay.export` / `model.electrophoresis.assay.apply` — save and reuse geometry-independent assay templates across different chips or gels.
- `model.boundary_condition.create` (`electric_potential`, `concentration`, `species_outflow`, `temperature`) and `model.load.create` (`current_density`, `species_flux`, `convection`, `surface_flux`, `heat_source`).
- `solve.electric` — solve steady ohmic conduction.
- `solve.electrophoresis` — solve steady or transient electrophoresis (also dispatched by `solve.run`).
- `solve.sweep` (and `fieldcraft-cli sweep <spec.json> [--out FILE.csv]`) — batch parameter and geometry trend sweeps returning JSON + CSV.
- `solve.probe`, `results.contour` (`concentration` with optional `species`, `electric_potential`, `conductivity`, `ph`, `temperature`, `electric_field`, `current_density`, `joule_heating`), `results.path`, `results.xy`, `results.export.vtu`, `results.export.csv`.

## References

- J. H. Knox, K. A. McCormack, *Temperature effects in capillary electrophoresis. 1: Internal capillary temperature and effect upon performance*, Chromatographia 38:207–214, 1994.
- D. Erickson, D. Sinton, D. Li, *Joule heating and heat transfer in poly(dimethylsiloxane) microfluidic systems*, Lab Chip 3(3):141–149, 2003.
- G. Y. Tang, C. Yang, C. K. Chai, H. Q. Gong, *Joule heating effect on electroosmotic flow and mass species transport in a microcapillary*, Int. J. Heat Mass Transfer 47(2):215–227, 2004.

- F. Kohlrausch, *Ueber Concentrations-Verschiebungen durch Electrolyse im Inneren von Lösungen und Lösungsgemischen*, Ann. Phys. 298(10):209–239, 1897.
- J. Newman, K. E. Thomas-Alyea, *Electrochemical Systems*, 3rd ed., Wiley, 2004.
- D. A. Saville, O. A. Palusinski, *Theory of electrophoretic separations. Part I: Formulation of a mathematical model*, AIChE J. 32(2):207–214, 1986.
- M. Bercovici, S. K. Lele, J. G. Santiago, *Open source simulation tool for electrophoretic stacking, focusing, and separation*, J. Chromatogr. A 1216(6):1008–1018, 2009.
- A. N. Brooks, T. J. R. Hughes, *Streamline upwind/Petrov–Galerkin formulations for convection dominated flows with particular emphasis on the incompressible Navier–Stokes equations*, Comput. Methods Appl. Mech. Engrg. 32(1–3):199–259, 1982.
- R. Codina, *Comparison of some finite element methods for solving the diffusion–convection–reaction equation*, Comput. Methods Appl. Mech. Engrg. 156(1–4):185–210, 1998.
- Y. Saad, M. H. Schultz, *GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 7(3):856–869, 1986.
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
- K. A. Ferguson, *Starch-gel electrophoresis—application to the classification of pituitary proteins and polypeptides*, Metabolism 13:985–1002, 1964.
- D. Rodbard, A. Chrambach, *Unified theory for gel electrophoresis and gel filtration*, Proc. Natl. Acad. Sci. USA 65:970–977, 1970.
- A. L. Shapiro, E. Viñuela, J. V. Maizel, *Molecular weight estimation of polypeptide chains by electrophoresis in SDS-polyacrylamide gels*, Biochem. Biophys. Res. Commun. 28:815–820, 1967.
- U. K. Laemmli, *Cleavage of structural proteins during the assembly of the head of bacteriophage T4*, Nature 227:680–685, 1970.
- N. C. Stellwagen, *Accurate molecular weight determinations of deoxyribonucleic acid restriction fragments on agarose gels*, Biochemistry 22:6186–6193, 1983.
- N. C. Stellwagen, C. Gelfi, P. G. Righetti, *The free solution mobility of DNA*, Biopolymers 42:687–703, 1997.
- J.-L. Viovy, *Electrophoresis of DNA and other polyelectrolytes: Physical mechanisms*, Rev. Mod. Phys. 72:813–872, 2000.
- J. R. Brody, S. E. Kern, *History and principles of conductive media for standard DNA electrophoresis*, Anal. Biochem. 333(1):1–13, 2004.
- T. Hirokawa et al., *Table of isotachophoretic indices*, J. Chromatogr. A 271:D1–D106, 1983.
- J. P. Hachmann, J. W. Amshey, *Models of protein modification in Tris-glycine and neutral pH Bis-Tris gels during electrophoresis*, Anal. Biochem. 342(2):237–245, 2005.
