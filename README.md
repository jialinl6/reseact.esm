# reseact.esm — ReSEACT: a differentiable regional chemical-transport model

ReSEACT is a 3-D chemical-transport model written as an **esm document** (`reseact.esm`,
esm 1.0.0): GEOS-FP meteorology, monotone flux-form PPM transport, the SuperFast
gas-phase mechanism with Fast-JX photolysis, PBL mixing, dry and wet deposition, and
NEI2016 emissions, on a native slice of the GEOS-FP 4°×5° grid (CONUS by default:
13×7×72 cells, 85,176 states). The model is compiled by EarthSciAST either to native
Julia or, through Reactant/XLA, to a StableHLO program that Enzyme differentiates.

The headline result (2026-09-05): the gradient of mean surface O₃ over 48 h of CONUS
with respect to all 160 runtime scalars of the model, in 47 min of loop time on one
40-core CPU node, exact to 1.3e-11 against the single-process reference. Five days is
the runner's default and projects to about 2 h of loop.

## Layout

| Path | What it is |
|---|---|
| `reseact.esm` | The model. Imports rules and components BY REFERENCE from sibling repos (see below). |
| `run_reseact.jl` | Native runner: SciML operator splitting on the CPU. The reference. |
| `run_reseact_reactant.jl` | Compiled runner: the same split through Reactant/XLA. |
| `run_reseact_adjoint.jl` | **The gradient runner.** Defaults to the 5-day CONUS adjoint. Its header is the authoritative record of what has been run, what it cost, and what is still unproven. |
| `tools/adjoint_gradient.jl` | The adjoint driver the runner wraps: host-lifted adaptive loops, per-macro-step checkpoints, replay, Enzyme VJPs, chemistry sharding. |
| `tools/shard_chem.jl`, `tools/shard_kernel.jl`, `tools/shard_exec.jl`, `tools/shard_worker.jl`, `tools/capacity_chem.jl` | Chemistry sharding (`RESEACT_ADJ_SHARDS`). `shard_chem.jl` owns the DECOMPOSITION, `shard_kernel.jl` the per-shard program, `shard_exec.jl` the EXECUTOR seam (`RESEACT_SHARD_EXEC=process`, the default, or `inprocess`), `shard_worker.jl` the Distributed worker end of the process executor. |
| `tools/frozen_device_loop.jl` | The differentiated map as ONE device program per macro-step half (`RESEACT_ADJ_DEVLOOP`, default off). A portability change for accelerators; slower on CPU. |
| `tools/rx_rhs.jl` | The compiled-RHS seam: every program in the repository is built here. |
| `tools/reactant_handoff/` | Traced integrator (`rx_traced_integrator.jl`), operator-split loop, symbolic block-Jacobian gather. |
| `prototypes/reseact_3d_chem/` | Split/build machinery shared by the runners (`split_common.jl`), block Jacobian, hybrid-coordinate coefficients. |
| `prototypes/reseact_3d_chem/geosfp_grids.jl` | The GEOS-FP **resolution table** — URL tokens, cell spacings, native extents, per-resolution CONUS box. Dependency-free, so the launcher and the drivers read the same rows. |
| `tools/diag/` | ~130 measurement probes and their sbatch files. Each probe's header records its measured result; they are the provenance for every number in the docs. |
| `tools/diag/README-retired.md` | The probes deleted with the emitter they measured, and which document each was the provenance for. |
| `run-model-jl/` | The Julia environment (Project + Manifest). |
| `DIFFERENTIABILITY_PLAN.md` | The adjoint plan, blockers, and §6: the wall-time campaign toward the 30-minute target, with every measured lever and negative result. |
| `HELPERS.md` | What each runner depends on and where the helpers should eventually live upstream. |
| `INDEX_RANGE_READS.md` | Plan for reading only the model's window out of the GEOS-FP files — what the pushdown seam already provides, the one missing reader capability, and what each step buys. |
| `tools/diag/README-nondet.md` | The XLA:CPU nondeterminism (race) and its workaround, on by default. |

## Prerequisites

* **Julia 1.12** (developed on 1.12.6). Linux x86-64; everything runs on CPU
  (XLA:CPU). The GPU backend is deliberately not used.
* **Sibling repositories**, checked out next to this one so that `../EarthSciDiscretizations/...`
  and `../EarthSciModels/...` resolve from `reseact.esm`, and so the Julia environment can
  `develop` the packages. State used for the 2026-09-05 results (all on GitHub under
  `EarthSciML/`):

  | Repo | State the 2026-09-05 results ran on | Role |
  |---|---|---|
  | `EarthSciAST` (`pkg/EarthSciAST.jl`) | branch `oop-delete` — the direct StableHLO emitter is the compiled backend and the out-of-place runtime walk is gone. Use `main` once it merges. | compiler: the `:oop` build product (compiled tree-walk IR) and `EarthSciASTReactantExt`'s direct emitter |
  | `EarthSciASTDiff` (`pkg/EarthSciASTDiff.jl`) | `main` `7f83c11` — REQUIRED: the driver calls `prepare_jacobian(; source_layout)`, which this commit adds | symbolic block Jacobian (`jac=:sym`) |
  | `EarthSciASTSplitter.jl` | `main` `35902c6` | transport / chemistry split |
  | `EarthSciIO` (`julia/`) | `main` `d109951` (v0.1.3) | GEOS-FP / NEI providers, on-disk cache |
  | `EarthSciDiscretizations` | `main` (`grids/latlon3d/`, `regridding/`, `reprojection/` identical on `main` and the `a9a7c3d` branch the runs used) | PPM stencil rules referenced by the model |
  | `EarthSciModels` | `main` ≥ `8a25818` (runs used `bf9a7e3`, which contains it) | GEOS-FP, NEI2016, SuperFast, Fast-JX, deposition components |

  **Since the 2026-10-28 stack sync** the model no longer runs on that EarthSciModels
  state: it binds the synced components (Fast-JX computing its own solar position,
  the 11-class Wesely land-use mosaic, the elevated NEI2016 sectors), which are on
  the `sync_emissions` branch of `jialinl6/EarthSciModels` until they merge. It also
  carries an `operator_compose` `translate` map that EarthSciAST requires from
  2026-09-07 on. Checked with the native runner (7x7x8, 10 min) on EarthSciAST
  `17c57b5bc` (2026-09-29, v0.2.0) and on `2f5e8a94d` (2026-10-28, v0.6.0), with
  EarthSciIO `e792c3f`; the two give the same digest to every printed digit. v0.6.0
  needs EarthSciASTSplitter's `EarthSciAST` compat widened past `0.1, 0.2` (its code
  is unchanged; `4d74456` with the widened compat was used). Two runner details
  this depends on: data-fed parameters no equation reads (the NEI species SuperFast
  does not use, ~400 of them) are bound to 0, since EarthSciAST from `04d471203`
  refuses an unsupplied one (`bind_unread_data!` in split_common.jl); and
  `build_evaluator`, which every runner builds through, is deprecated in v0.6.0 and
  goes in the next minor release (`esm_problem` replaces it). On the same machine
  the v0.6.0 build took as long as v0.2.0's (88 s vs 100 s) but the 10-minute solve
  took 657 s against 49 s -- not yet investigated. The results above ran on the
  pre-sync model.

  The runner's provenance block prints exactly these for any run, so compare against
  it rather than this table when in doubt. `tools/diag/provenance/` keeps the patch
  that was uncommitted in EarthSciASTDiff at the time of the 48 h runs (now `7f83c11`, compat widened in `0bd517f`).

  **`EarthSciMLBase`** is a seventh sibling, but not a package in the environment:
  `prototypes/reseact_3d_chem/blockdiag_local.jl` `include`s its `src/map_algorithm.jl`,
  `src/blockdiagonal.jl` and `ext/polyester_map.jl` straight from a checkout at
  `../EarthSciMLBase` (no `.jl` suffix), or from the `src/` that `EARTHSCIMLBASE_SRC`
  points at. The provenance block does not report it. Since 2026-11-07 the native runner
  factors and solves the chemistry W with `MapPolyester`, which that checkout must
  provide: branch `perf/map-polyester` of `jialinl6/EarthSciMLBase.jl` (based on
  `59d7ee086`) until it merges. With an older checkout `run_reseact.jl` stops at
  `MapPolyester()` with an `UndefVarError`; the compiled and adjoint runners do not use it.

  The Manifest pins Reactant v0.2.280 and Enzyme v0.13.199. It still RECORDS
  EarthSciAST as v0.1.1 while the checkout's Project.toml says 0.2.0; path-developed
  packages load from the path regardless, and the `Pkg.develop` step below re-resolves
  the record. (EarthSciASTDiff's compat was widened to `0.1, 0.2` for the same reason.) Other Reactant versions
  have not been validated; 0.2.274–0.2.284 have all shown the checkpointing bug noted
  in the plan, and the race workaround is required on every one of them.

## Setting up on another machine

1. Clone this repo, the six siblings and EarthSciMLBase (as `EarthSciMLBase`, see above)
   into one directory.
2. Re-point the environment's development paths. `run-model-jl/Manifest.toml` records
   them as absolute paths (`path = "/projects/.../EarthSciAST/pkg/EarthSciAST.jl"` etc.).
   From the repo root:
   ```bash
   julia --project=run-model-jl -e '
     using Pkg
     Pkg.develop(path="../EarthSciAST/pkg/EarthSciAST.jl")
     Pkg.develop(path="../EarthSciASTDiff/pkg/EarthSciASTDiff.jl")
     Pkg.develop(path="../EarthSciASTSplitter.jl")
     Pkg.develop(path="../EarthSciIO/julia")
     Pkg.instantiate(); Pkg.precompile()'
   ```
3. Data. EarthSciIO caches GEOS-FP and NEI slices under `$EARTHSCIDATADIR`
   (default `/scratch.local/$USER/earthsci-cache`; never a home directory with an inode
   quota). Set it, and make the NEI2016 mirror resolvable: the component
   `EarthSciModels/components/earthsci_data/nei2016_monthly.esm` points at
   `../../data/...`, so create `EarthSciModels/data -> $EARTHSCIDATADIR` (gitignored).
   `EARTHSCI_OFFLINE=1` forbids downloads. The 48 h CONUS gradient needs three days of
   GEOS-FP files (the forcing window plus the day its final bracket lands in) and the
   NEI2016 monthly files for the month.
4. `export RESEACT_RXENV=$PWD/run-model-jl` (the probes and sbatch files read it).

## Running

Everything of production size is a **batch job**: it wants a whole 40-core node with
160 GB. Never run a CONUS build in a shared interactive cgroup (page-fault thrash for
hours; see the plan's operational note).

```bash
mkdir -p logs
sbatch tools/diag/adjoint_conus_5d.sbatch          # 5-day CONUS gradient (the default)
sbatch --export=ALL,RESEACT_ADJ_NMACRO=576 tools/diag/adjoint_conus_5d.sbatch   # 48 h
```

### Independent chemistry in the CPU forward runner

The example uses the bundled SuperFast model on the 94 × 51 × 30 North
America grid. Set the usual
meteorology, date, emissions and seed options for the window. For a
20-thread allocation, the solver options for this configuration are

```bash
RESEACT_RES=0.5x0.625_NA RESEACT_NLEV=30 RESEACT_CELL_CHEM=absolute \
    julia --project=run-model-jl -t 20 run_reseact.jl
```

The option selects transport-first Lie–Trotter splitting every 300 s,
SSPRK22, midpoint forcing, and independent Rosenbrock23 steps of at most
75 s per cell. It uses the symbolic chemistry Jacobian and shares symbolic
PPM faces and edges. Each trial must pass the cell RMS check (relative
tolerance 1e-2, absolute tolerance 1e-6 ppb) and each species may drop by
at most half its starting magnitude plus half the absolute tolerance.
`combined` uses the maximum endpoint-scaled component error in place of
the RMS and keeps the same decay limit. Reported chemistry step counts
sum over cells. A failed transport interval or stalled cell stops the run.

Unset the option or use `off` to keep the shared solver with its own
settings. Selecting `off` alone does not configure the B benchmark.
Set `RESEACT_SHARE_PPM=1` to share face fluxes and interpolated edges,
or `0` for the original expressions. The default is `1` with independent
cells and `0` with shared chemistry. For controlled comparisons set the
transport algorithm, tolerances, forcing time and state reordering explicitly
since their defaults can also differ between chemistry modes.

#### Using a different mechanism

Set `RESEACT_MODEL` to the coupled document. The runner finds the one
pointwise `operator_compose` with `Transport3D`. It copies the connected
scalar models and reaction systems to a one-cell document, retaining the
original compositions, translations and relative references. A component
can be declared in either `models` or `reaction_systems`.

- Each cell state must correspond to one transported tracer in the grid
  chemistry split. The only extra state is `Transport3D.m`, with zero
  chemistry tendency. The cell RMS includes its zero error. The runner's
  existing diagnostics require unique O3, OH and NO2 state names.
- Use `variable_map` with `param_to_var` for external inputs. Each field
  needs one producer on (lon, lat, lev) independent of the evolving states.
  A producer that is a plain number is taken as a constant of the cell.
  Other parameters must be finite scalars in the compiled grid model.
  Model-specific forcing providers, rates and seed mappings are still
  the responsibility of the coupled configuration.
- The shared PPM optimization checks the standard three-axis transport
  templates and their boundary stencils. It preserves the original flux
  expressions. Disable it for a different stencil.
- The cell solver uses dense LU on each worker by default. For a large
  mechanism set `RESEACT_CHEM_LU=sparse`: one elimination pattern without
  pivoting, taken from the symbolic Jacobian and shared by all cells. With
  the 271 species of `reseact_fullchem.esm` one step attempt takes 43 µs
  instead of 3.8 ms, and the results agree to round-off.
- `reseact_fullchem.esm` on the example grid needs about 136 GiB. Most of it
  is allocated by one thread, so on a node with two memory banks of 128 GB
  it can fill one bank and make the start-up very slow. Start Julia with
  `numactl --interleave=all` there.
- At startup the runner warns once if the document, grid (including its
  origin), or chemistry tolerances differ from the example configuration.
  The warning allows exploratory runs to proceed. Check a new combination
  against a tighter reference before relying on the 75 s cap and decay
  limit. Incompatible algorithms and invalid tolerances remain errors.

Forcing providers are selected separately from the solver. List the
fields the coupled document actually reads, using the variable names
in the input files. A comma separates fields within a list.

| Environment variable | Meaning when set | Default |
| --- | --- | --- |
| `RESEACT_GEOSFP_A3CLD_EXTRA` | Extra GEOS-FP A3cld fields such as `QL` | None |
| `RESEACT_NEI_SPECIES` | Species in the merged NEI file | `NO,NO2,CO,ISOP,FORM` |
| `RESEACT_NEI_ELEVATED` | Sector lists such as `ptegu:NO,NO2;othpt:CO` | Merged list in all six sectors |

Quote the elevated list in the shell. Once a nonempty list is supplied,
omitted sectors supply no fields. The available sector names are
`ptegu`, `ptnonipm`, `pt_oilgas`, `othpt`, `cmv_c3` and `cmv_c1c2`.

Run the small layout and integration tests from the repository root
with the same sibling EarthSciMLBase checkout used by the runner.

```bash
julia --project=run-model-jl -t 4 tools/cell_chemistry/runtests.jl
```

The Reactant and adjoint drivers have separate numerical implementations and reject a
request for the native cell solver. Their gradients do not describe this
forward trajectory. Local checks of chemistry derivatives hold the
accepted step sequence fixed. Differentiating a full trajectory also
requires matching SSPRK22 transport, field extraction, forcing refresh,
the nonnegative clamp and replay of each cell's accepted steps.

### Resolution

`RESEACT_RES` selects the GEOS-FP grid; the row carries the URL, the cell
spacings, the native extent and the **CONUS index box**, so the same geography
(lon −125..−65, lat 26..50) is simulated at whichever resolution is asked for:

| `RESEACT_RES` | native grid | CONUS columns | A3dyn per day |
|---|---|---|---|
| `4x5` (default) | 72 × 46 × 72 | 13 × 7 = 91 | 28 MB |
| `2x2.5` | 144 × 91 × 72 | 25 × 13 = 325 | 111 MB |
| `0.25x0.3125` | 1152 × 721 × 72 | 193 × 97 = 18,721 | 3.8 GB |
| `0.25x0.3125_CH` | 225 × 161 × 72 | (China domain) | — |

The vertical is 72 hybrid levels in all of them, so `NLEV` and the `dA`/`dB`/
`Ap`/`Bp` tables never change with the horizontal.

**Measured scaling** (2026-09-06, one whole node per arm, 8 chemistry shards):

| arm | forward | backward | loop | all in |
|---|---|---|---|---|
| 4x5, 48 h | 1.160 s/window | 3.657 s/window | 46 min | 1 h 11 m |
| 4x5, 5 day | 1.147 s/window | 3.647 s/window | 1 h 55 m | 2 h 21 m |
| 2x2.5, 48 h | 4.088 s/window | 12.419 s/window | 2 h 38 m | 3 h 21 m |
| 2x2.5, 5 day | 4.185 s/window | 12.509 s/window | 6 h 41 m | 7 h 25 m |

Cost is **linear in cells, slightly sublinear**: 2x2.5 has 3.57× the columns and
costs 3.43× the 48 h loop and 3.48× the five-day loop. The window is linear too
— each five-day arm is 2.5× its own 48 h, with no degradation over 120 h. Halving the cell width did *not* force more substeps — the
adaptive controller took 28,384 inner steps against 27,973, because at 300 s
macro steps the substep count is set by accuracy, not CFL. Setup scales
sublinearly too (build 226 → 330 s). Full breakdown, including which per-window
line grew by how much, in `tools/diag/adjoint_res_scaling.sbatch`'s header. The nested North-America,
Europe and Asia domains are **not** offered: both mirrors carry only their
`soil` files, no meteorology, at every year sampled — high resolution over CONUS
means slicing the global 0.25° files, which the whole-file reader cannot yet do
economically (see `INDEX_RANGE_READS.md`).

```bash
sbatch --job-name=adjres-2x25-48h --time=12:00:00 \
       --export=ALL,RESEACT_RES=2x2.5,RESEACT_ADJ_NMACRO=576 \
       tools/diag/adjoint_res_scaling.sbatch
```

Small demonstration (minutes, any machine, all four validation stages):

```bash
RESEACT_NLON=6 RESEACT_NLAT=6 RESEACT_NLEV=8 RESEACT_ADJ_NMACRO=3 \
RESEACT_ADJ_CLAMP=0 RESEACT_ADJ_UJITTER=1e-1 RESEACT_ADJ_STAGES=fwd,adj,ref,fdtape \
julia --project=run-model-jl run_reseact_adjoint.jl
```

### Photolysis: table or column Fast-JX

Two versions sit side by side; the model file chooses between them.

| | Table Fast-JX (default) | Column Fast-JX |
|---|---|---|
| Model file | `reseact.esm` | `reseact_fjreal_c3L30.esm` (30 levels) |
| What it computes | the 18 band fluxes are looked up in a table by pressure and sun angle (clear sky, one climatological column) | the radiative transfer of every column at every macro step, with Cloud-J 8.0.2's physics: the column's own pressure, temperature, humidity and clouds, the weather data's total ozone, 18 bands |
| Inputs beside the usual ones | none | five more GEOS-FP fields (`QL`, `QI`, `TAUCLW`, `TAUCLI`, `TO3`); the UV albedo and the ozone profile shape of the model date's month (twelve small files in EarthSciModels, `components/earthsci_data/fjclim/`) |

The cross sections and the 13 photolysis rates are the same in both. A run of `reseact.esm` is not
changed by anything the column version added.

The column version with the forward driver:

```bash
RESEACT_MODEL=$PWD/reseact_fjreal_c3L30.esm RESEACT_FJ_COLUMN=1 RESEACT_PRUNE_UNREAD=FJColumn. \
ESS_RECURRENCE_GROUP_TEMPORARIES=1 ESS_RECURRENCE_GROUP_FUSE=1 RESEACT_NLEV=30 \
julia --project=$RESEACT_RXENV run_reseact.jl
```

- It needs EarthSciModels on branch `column-fastjx` (the component
  `components/gaschem/fastjx/fjreal_c3L30.esm`; its generator and notes are in
  `components/gaschem/fastjx/column/`) and EarthSciAST from the fork branch
  `perf/recurrence-group-sweep`. The two `ESS_RECURRENCE_GROUP_*` switches are that branch's; without
  them the column solve is not compiled as a loop and the build does not finish in useful time.
- The photolysis month follows the model date (`RESEACT_EPOCH`). No setting chooses it, and a missing
  monthly file stops the run.
- The model file is generated for one level count (30). For another one, generate it again
  (the generator's README).
- Cost against the table version, one model day, 20 threads at 0.5° × 0.625° and 8 at 4° × 5°
  (December 2026, shared nodes, so rough): 774 s against 757 s at 4° × 5° (CONUS box), 3,859 s against
  3,798 s at 0.5° × 0.625° (North America box, 94 × 51 × 30), where the photolysis takes 1.1 s of a
  5-minute step of about 9 s. The chemistry part builds in 206 s against 73 s there, and the run
  peaks at 81 GB against 28 GB: ask for 120 GB.

The column version with the gradient driver takes the same settings and two more:

```bash
RESEACT_MODEL=$PWD/reseact_fjreal_c3L30.esm RESEACT_FJ_COLUMN=1 RESEACT_PRUNE_UNREAD=FJColumn. \
ESS_RECURRENCE_GROUP_TEMPORARIES=1 ESS_RECURRENCE_GROUP_FUSE=1 RESEACT_NLEV=30 \
ESS_OOP_BUFFER_DROP='(^|__)FJColumn\.(?!Fc_)' RESEACT_CAP_NLEV=30 \
julia --project=$RESEACT_RXENV run_reseact_adjoint.jl
```

- `ESS_OOP_BUFFER_DROP` (a switch of the same EarthSciAST branch) keeps the component's internal arrays
  out of the compiled step and reverse programs, which read only its 18 layer fluxes.
  `RESEACT_CAP_NLEV=30` is for chemistry workers (`RESEACT_ADJ_SHARDS`): their document is loaded at
  the level count the model file was generated for.
- The photolysis reads no model state, so the differentiated programs take its fluxes as given and
  the gradient with respect to the state and to every parameter outside the photolysis is complete.
  No derivative is formed with respect to the component's own scalars (the log names them).
- The photolysis is evaluated at each macro step's forcing time (`RESEACT_FORCING_TIME=midstep`, the
  default) in the forward pass, the replay and the backward sweep; with workers the driver sends
  them the fluxes with the other lane inputs.
- `RESEACT_SUBCYCLE` and `RESEACT_BUCKET` refuse a model with the component.

### The compiled right-hand side

Every compiled program in this repository — the two operator-split halves, the
symbolic Jacobian band model, and the capacity build inside each chemistry
shard — is built through one seam, `tools/rx_rhs.jl`, and that seam builds one
thing:

```julia
rx_rhs(f; var_map) == EarthSciASTReactantExt.direct_rhs_with_buffers(f; var_map)
```

`build_evaluator(doc; form = :oop)` returns the compiled tree-walk IR, and
EarthSciAST's direct emitter lowers that IR to StableHLO operation by operation:
no Julia broadcast trace in between, no fallback, and a construct it cannot
lower is a `EarthSciAST.DirectEmitError` naming the construct and the rule it
came from. Every driver prints what it compiled through on its first line, and
so does every chemistry shard worker.

The `:oop` build product is not callable on host arrays — it is IR, and calling
it raises `E_TREEWALK_OOP_NOT_EVALUABLE`. The checks OF THE BUILD (the
base-point finiteness guards and `validate_plan`) therefore evaluate the
compiled program once at the point being checked, through `rx_host_eval`: one
`@compile` of the program under test plus a host→device→host round trip. Host
evaluation of a model outside the compiled lane is `build_evaluator(form =
:inplace)`'s `f!`.

`RESEACT_RHS` is no longer a switch. A stale `RESEACT_RHS=traced` in an
environment or an sbatch file is refused by name rather than falling through to
the emitter that remains.

### The Julia environment

`run-model-jl` pins Reactant v0.2.280 and develops the released siblings from
the main checkouts. Three things needed by the compiled lane are on branches:
EarthSciAST's direct emitter, and the `faq`-node-tag fixes in
EarthSciASTSplitter and EarthSciASTDiff, without which the operator split copies
the whole tendency into both halves and the symbolic Jacobian comes back empty
(AGREEMENT.md section 2). Until those merge, run out of a hand-built project:

```bash
export JULIA_DEPOT_PATH=/scratch/$USER/oopretire-depot:/projects/illinois/eng/cee/ctessum/ctessum/.julia
export RESEACT_RXENV=/scratch/$USER/directonly-env      # Reactant 0.2.285 + the three branches
julia --project=$RESEACT_RXENV run_reseact_adjoint.jl
sbatch tools/diag/adjoint_conus_48h_direct.sbatch        # the 48 h CONUS gradient
```

**After those three branches merge**, `run-model-jl` needs two changes and no
others — it is not edited here because until the merge it would stop resolving:

```bash
julia --project=run-model-jl -e 'using Pkg; Pkg.add(name="Reactant", version="0.2.285")'
julia --project=run-model-jl -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

Reactant 0.2.285 is not optional: it is the version every number recorded since
2026-09-14 was measured on. Other versions have not been validated; 0.2.274–
0.2.284 have all shown the checkpointing bug noted in the plan, and the XLA:CPU
race workaround is required on every one of them.

What the compiled lane costs at 6x6x8 and what remains unproven is in
`run_reseact_adjoint.jl`'s header; where its compile time goes is
[COMPILE_COST.md](COMPILE_COST.md); that it computes the same thing as the
measurements it replaced is [AGREEMENT.md](AGREEMENT.md).

Every default in the runner is a `get!`, so the environment wins. The knobs that
matter: `RESEACT_RES` (GEOS-FP resolution), `RESEACT_NLON/NLAT/NLEV` and
`RESEACT_LON0/LAT0` (grid box, defaulting to the resolution's CONUS footprint),
`RESEACT_ADJ_NMACRO` (300 s macro steps),
`RESEACT_ADJ_SHARDS` (chemistry worker processes, default 8, 0 = single process),
`RESEACT_ADJ_JAC` (`sym`), `RESEACT_ADJ_STAGES` (`fwd,adj[,ref,fdtape]`),
`RESEACT_ADJ_OBJ` (objective, default `SuperFast.O3:surf`), `RESEACT_LABEL`,
`RESEACT_ADJ_CSV` (gradient output), `RESEACT_FORCING_TIME` (`midstep`, the default:
the chemistry's time-dependent inputs at the macro-step midpoint, as GEOS-Chem over
its chemistry step; or `stage`, at every stage time, the exact reference; all three
runners take it, see `HELPERS.md`), `RESEACT_TRANSPORT_FORCING_TIME` (`midstep`, the
default, or `stage`: the same choice for the transport's inputs, see `HELPERS.md`). The runner prints a **provenance block** at
start — the git HEAD and dirty state of this repo and of every developed sibling — so
a logged result can be tied to commits.

The forward-only runners: `julia --project=run-model-jl -t 8 run_reseact.jl` (native) and
`run_reseact_reactant.jl` (compiled); see `HELPERS.md` for their cost and agreement.

Smoke check (native, 7×7×8 window, 2016-01-01 18:00Z + 10 min, i.e.
`RESEACT_NLON=7 RESEACT_NLAT=7 RESEACT_NLEV=8 RESEACT_T0=64800 RESEACT_SOLVE_SECS=600`):
the last digest row, t = 18.17 h (O3_min O3_mean O3_max OH_max NO2_mean | rms_int), then
the `RESULT` line's step counts, should read

```text
default (chemistry and transport midstep):
  39.72163 39.96087 39.99911 2.537e-04 8.023e-03 | 1.91e-03, nT=3 nC=78 nbisect=0
stage (RESEACT_FORCING_TIME=stage RESEACT_TRANSPORT_FORCING_TIME=stage):
  39.72160 39.96088 39.99911 2.543e-04 8.023e-03 | 1.91e-03, nT=3 nC=102 nbisect=0
```

## What to expect (CONUS 13×7×72, 40-core node, 2026-09-05)

| | |
|---|---|
| setup (build ~4 min, Jacobian prep ~1 min, four compiles ~10 min, 8 shards ~10 min) | ~20 min |
| 48 h loop: forward 1.16 s/window, backward 3.66 s/window | 46 min (1 h 11 m all in) |
| **5-day loop: forward 1.15 s/window, backward 3.65 s/window** | **1 h 55 m (2 h 21 m all in)** |
| memory | ~3.5 GB per worker, driver peak ~45 GB |
| gradient checks | replay lands 0.0 at every one of 1,440 checkpoints, 0 retries over 70,401 VJP calls, J to 13 digits vs the 48 h runs |

The five-day window **has now been run end to end** (slurm 10386110, 2026-09-06):
1,440 macro steps, 70,401 accepted inner steps, J = 27.0756235696808 ppb. Days
3–5 are no longer unpaid-for. The same run at 2x2.5 is in
`tools/diag/adjoint_res_scaling.sbatch`, whose header carries the resolution
scaling.

The per-window budget, the remaining levers toward the 30-minute target, and the
measured negatives (including why the transport VJP costs 22x its step and what would
fix it) are in `DIFFERENTIABILITY_PLAN.md` §6.

## Rules learned the hard way

* No caches that grow with grid × run length (forcing-epoch cache, kept inner tapes):
  the model has to run far larger than CONUS.
* CPU only. The Quadro nodes' FP64 rate rules the GPU backend out.
* Measure in place; two "in-driver is 10x slower" inferences were wrong.
* The XLA:CPU race workaround (`sync=true`, vector width 128) stays on: it costs ~6%
  and buys 525x on O₃ agreement.
* `/tmp` is RAM and counts against the cgroup; the scratchpad is node-local and
  invisible to batch jobs. Write results under `logs/` (gitignored).
