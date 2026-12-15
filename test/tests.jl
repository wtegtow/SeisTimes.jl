using Test
using LinearAlgebra: Symmetric, eigvals
using StaticArrays: SMatrix, SVector
using SeisTimes: fast_sweep, scheme_from_symbol, stencil_width
using SeisTimes: Solid, compute_viscosities, phase_velocity, group_velocity, _eigvals_3d

const VP = 2000.0
const VS = 1000.0

function homogeneous_velmod(coords::NTuple{D}, vp, vs) where D
    velmod = zeros(D == 2 ? 7 : 13, length.(coords)...)
    for (I, x) in zip(CartesianIndices(length.(coords)), Iterators.product(coords...))
        velmod[1:D, I] .= x
    end
    selectdim(velmod, 1, D + 1) .= vp
    selectdim(velmod, 1, D + 2) .= vs
    return velmod
end

tt_analytic(coords, src, v) = [sqrt(sum(abs2, x .- src)) / v for x in Iterators.product(coords...)]

# boundary layers are extrapolated, not solved, so only the interior is compared
function interior_error(tt, tt_ana, scheme)
    ns    = stencil_width(scheme_from_symbol(scheme))
    inner = map(n -> 1+ns:n-ns, size(tt))
    return maximum(abs.(tt[inner...] .- tt_ana[inner...])) / maximum(tt_ana)
end

function test_homogeneous(coords, src, modes, tol)
    velmod = homogeneous_velmod(coords, VP, VS)
    for (mode, v) in modes, scheme in (:LxFS3, :LxFS5)
        @testset "$mode $scheme" begin
            res = only(fast_sweep(velmod, [src], mode, scheme; log_level=:error))
            @test res.converged
            @test interior_error(res.traveltimes, tt_analytic(coords, src, v), scheme) < tol
        end
    end
end

@testset "Homogeneous isotropic 2D" begin
    coords = ntuple(_ -> 0.0:10.0:500.0, 2)
    test_homogeneous(coords, (130.0, 370.0), (:P => VP, :S => VS), 0.01)
end

@testset "Homogeneous isotropic 3D" begin
    coords = ntuple(_ -> 0.0:25.0:500.0, 3)
    test_homogeneous(coords, (130.0, 250.0, 370.0), (:P => VP, :S1 => VS, :S2 => VS), 0.025)
end

@testset "LxFS1 warm start" begin
    coords = ntuple(_ -> 0.0:10.0:200.0, 2)
    model = homogeneous_velmod(coords, VP, VS)
    sources = [(100.0, 100.0), (0.0, 80.0)]
    solve(scheme; kwargs...) = fast_sweep(model, sources, :P, scheme; criterion=:L2, log_level=:error, kwargs...)
    first_order = solve(:LxFS1)
    limited = solve(:LxFS1; max_iter=1)
    for scheme in (:LxFS3, :LxFS5)
        for (base, result) in zip(first_order, solve(scheme))
            @test base.converged && result.converged
            n = length(base.L2_error)
            @test length(result.L2_error) > n
            @test result.L2_error[1:n] == base.L2_error
            @test result.L∞_error[1:n] == base.L∞_error
        end
        for (base, result) in zip(limited, solve(scheme; max_iter=1))
            @test !result.converged
            @test result.traveltimes == base.traveltimes
            @test result.L2_error == base.L2_error
        end
    end
end

@testset "Global viscosity across many stiffnesses" begin
    coords = ntuple(_ -> 0.0:10.0:320.0, 2)
    model = homogeneous_velmod(coords, VP, VS)
    # Exceed the former 1000-stiffness cutoff with isotropic cells.
    vp = selectdim(model, 1, 3)
    vp[:] .= VP .+ (1:length(vp))
    model[6, end, end] = 0.2
    model[7, end, end] = -0.1
    solid = Solid(model)
    @test length(solid.unique_stiffnesses) > 1000
    visc = compute_viscosities(solid)
    # Only the last cell can contribute a ratio above one.
    reference = compute_viscosities(Solid(model[:, end:end, end:end]))
    @test maximum(reference[2]) > 1.0
    @test visc[2] ≈ max.(1.0, reference[2])
end

@testset "Viscosity matches full angular sampling" begin
    # Independent reference using separate phase and group velocities per mode.
    for D in (2, 3)
        coords = ntuple(_ -> 0.0:1.0, D)
        model = homogeneous_velmod(coords, VP, VS)
        iso = compute_viscosities(Solid(model))
        @test all(v -> all(x -> isapprox(x, 1.0), v), iso)

        if D == 2
            model[6:7, 1, 1] .= (0.20, -0.10)
            directions = [(cosd(θ), sind(θ)) for θ in 0:3:360]
        else
            model[7:13, 1, 1, 1] .= (0.12, 0.18, 0.08, 0.04, 0.03, 0.05, 0.02)
            directions = [(sind(φ)*cosd(θ), sind(φ)*sind(θ), cosd(φ))
                          for θ in 0:3:360 for φ in 0:3:90]
        end
        solid = Solid(model)
        peaks = zeros(D, D)
        for c in solid.unique_stiffnesses, direction in directions, m in 1:D
            n = SVector(direction)
            v = phase_velocity(c, n, m)
            g = group_velocity(c, n, m)
            peaks[:, m] .= max.(peaks[:, m], abs.(g / v))
        end
        @test hcat(compute_viscosities(solid)...) ≈ peaks rtol=1e-7
    end
end

@testset "Symmetric 3D eigenvalues" begin
    for A in ([4.0 1 2; 1 5 1; 2 1 6],
              [2.0 0 0; 0 2 0; 0 0 2],
              [2.0 1 1; 1 2 1; 1 1 2],
              [2.0 1 1; 1 2 1; 1 1 2+1e-10])
        λ = _eigvals_3d(SMatrix{3,3}(A))
        ref = reverse(eigvals(Symmetric(A)))
        @test maximum(abs, λ .- ref) <= sqrt(eps()) * maximum(abs, ref)
    end
end
