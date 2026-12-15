# SeisTimes

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://wtegtow.github.io/SeisTimes.jl/dev/)
[![Build Status](https://github.com/wtegtow/SeisTimes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/wtegtow/SeisTimes.jl/actions/workflows/CI.yml?query=branch%3Amain)

SeisTimes computes first-arrival times for seismic P and S waves on regular 2D and 3D grids. It solves the anisotropic eikonal equation by fast sweeping and supports heterogeneous isotropic and anisotropic media.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/wtegtow/SeisTimes.jl")
```

## Quick start

Compare S-wave traveltimes in the same layered model with and without vertical transverse isotropy (VTI). The source is at (100 m, 400 m). Install GLMakie once with `Pkg.add("GLMakie")` for the plot.

```julia
using SeisTimes, GLMakie

x = z = 0.0:5.0:500.0
iso = zeros(7, length(x), length(z))
iso[1, :, :] .= x
iso[2, :, :] .= z'
iso[3, :, :] .= 2000.0  # P-wave velocity (m/s)
iso[4, :, :] .= 1000.0  # S-wave velocity (m/s)
iso[5, :, :] .= 2200.0  # Density (kg/m³)

# A layer with slower S waves between 85 and 165 m depth
iso[3, :, 18:34] .= 2200.0
iso[4, :, 18:34] .= 750.0

vti = copy(iso)
vti[6, :, :] .=  0.20  # ε
vti[7, :, :] .= -0.10  # δ

sources = [(100.0, 400.0)]
s_iso = fast_sweep(iso, sources, :S, :LxFS5; tol=1e-5)[1]
s_vti = fast_sweep(vti, sources, :S, :LxFS5; tol=1e-5)[1]
@assert s_iso.converged && s_vti.converged

fig = Figure(size=(800, 420))
for (i, (title, result)) in enumerate((("S (iso)", s_iso), ("qS (VTI)", s_vti)))
    ax = Axis(fig[1, i]; title, yreversed=true, xlabel="x [m]", ylabel="z [m]")
    im = contourf!(ax, x, z, result.traveltimes; levels=100, colormap=:glasbey_bw_minc_20_n256)
    Colorbar(fig[2, i], im; vertical=false, height=8, label="time [s]")
end
display(fig)
```

![S-wave traveltime contours for the isotropic and VTI models](docs/assets/img1.png)

## Velocity model layout

Each field occupies one slice along the first dimension of the array. Use a regular grid and set all anisotropy parameters to zero for isotropic media.

| Field | 2D `(7, nx, nz)` | 3D `(13, nx, ny, nz)` |
|---|---|---|
| Coordinates (m) | 1–2: x, z | 1–3: x, y, z |
| P- and S-wave velocities (m/s) | 3–4: vp, vs | 4–5: vp, vs |
| Density (kg/m³) | 5: ρ | 6: ρ |
| Anisotropy parameters | 6–7: ε, δ | 7–13: ε₁, ε₂, γ₁, γ₂, δ₁, δ₂, δ₃ |

## `fast_sweep`

```julia
results = fast_sweep(velmod, sources, wavemode, scheme;
    max_iter  = 5000,    # Maximum iterations per solver stage
    criterion = :L8,     # :L8 (maximum absolute change) or :L2 (Euclidean norm)
    tol       = 1e-6,    # Stop when the selected norm falls below this value
    log_level = :info,   # :debug, :info, :warn or :error
    verbose   = false,   # Show live progress
    save      = nothing  # Optional HDF5 output path
)
```

| Argument | Accepted values |
|---|---|
| `velmod` | Model array or path to a `.npy`, `.npz` or `.jld2` file. NPZ and JLD2 files must contain the key `velmod`. |
| `sources` | Vector of `(x, z)` or `(x, y, z)` coordinates in metres, or a whitespace-delimited file with one source per row. |
| `wavemode` | 2D: `:P`, `:S`. 3D: `:P`, `:S1`, `:S2`. |
| `scheme` | `:LxFS1`, `:LxFS3` or `:LxFS5` for first-, third- or fifth-order stencils. |

The solver returns one result per source in input order. Check `result.converged` before using `result.traveltimes` (seconds). Each result also includes `L2_error`, `L∞_error` and `time_taken`.

## Save and load results

Using the model and source from the quick start, save a P-wave calculation and reload its first traveltime grid.

```julia
fast_sweep(iso, sources, :P, :LxFS5; save="traveltimes.h5")
results = load_fast_sweep_result("traveltimes.h5", Val(2))  # Val(3) for 3D
@assert results[1].converged
t = results[1].traveltimes
```
