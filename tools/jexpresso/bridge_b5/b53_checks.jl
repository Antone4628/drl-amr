# Bridge B5.3: the checks of the glue's two registered indicators, `modal` and
# `face_jump`: each against values worked on paper, the reading at the
# initial time, and the element order.
#
# Plain Julia runs this file as its script. Jexpresso's project is the active
# project and `backends/jexpresso` is a package directory on the load path.
# The process runs in a directory of its own, outside the clone, with `meshes`
# linked in and with OPENBLAS_NUM_THREADS=1.
#
# B53_MESH names one of two meshes of the bridge's own case,
# `advection2d_dg_bridge` (`periodic` or `walled`), B53_CASES is the bank's
# `cases` directory, and B53_CONTROL is the lines file of B5.2's control
# (`b52_controls.py`, its second version) on the same mesh, from which the
# pinned digests of the solution's indicators are read.
#
# It includes `bridge_b4/b41_dry_run.jl` in that file's host mode, and through
# it B3.2's and B3.1's files, for their helpers. Every check here goes through
# `b31_check`, so one count of failures serves the files.
#
# The file has two parts.
#
# On arrays, with no case: the instances of the B5 explanation file (B5.3,
# beat 1, section 3) as nodal arrays and face lists typed here, handed to the
# glue's `modal_indicator` and `face_jump_indicator`. An array is
# `values[e, i, j]` with i ascending in x and j in y. A slice is 1 for x-min,
# 2 for x-max, 3 for y-min and 4 for y-max. The paper values are the ones the
# control `b53_controls.py` computes by a second arithmetic.
#
# On a run: one episode at its initial time, with a reading at the base mesh
# and after each of three refines of B3.1's fixed point (16, 19, 31 and 43
# elements, epochs 1 to 4), and no advance.
#
# The signals judged here (the B5 explanation file, B5.3, beat 1, section 7):
#
#   M3   `modal_indicator` gives 2 sqrt(2) / 3 and sqrt(13) / 3 at ngl 2, and
#        sqrt(2) / 3 and sqrt(85) / 9 at ngl 5
#   J1   `face_jump_indicator` gives 3/2 on the conforming pair at ngl 2,
#        1/10 + 7 sqrt(21) / 90 on an x face and on a y face at ngl 5, and 0
#        exactly on a continuous pair
#   J2   a reversed face gives 5/2 at ngl 2 and 1/5 + 7 sqrt(21) / 45 at ngl 5
#   J3   on a 2:1 face the upper child gives 3/2 on parent and child, the
#        lower child 1/2, and both children 1, 3/4 and 1/4: at ngl 2 with an
#        `interp` typed here, at ngl 5 with one built here from the Lagrange
#        formula, and at the solver's ngl with the solver's own
#   J4   an element in no list reads 0
#   Z1   each of J1 to J3 misses its value when its input is planted wrong:
#        the two halves exchanged, the reversal flag turned over, an x slice
#        given for a y slice
#   O3   under a permutation of three elements `modal` keeps its bits;
#        `face_jump` keeps its bits with the lists in their order and agrees
#        to 1e-15 with the lists shuffled
#   L7   through `compute_error` at the initial time: `modal` is finite and
#        above zero on every element at all four states; on the base mesh
#        `modal` on the element that holds the solution's largest nodal value
#        equals the largest `modal` to 1e-9 and is at least 1e-2 of that nodal
#        value times sqrt(hx hy); `face_jump` is at most 1e-12 of the
#        solution's largest absolute value at all four states; every digest
#        is B5.2's control's
#   W7   on the base mesh, through `reduce_errors` with the run as context:
#        `face_jump` on the field xi of each element's own coordinates is
#        2 n_x hy / (n_x hy + n_y hx), with n_x and n_y the element's x sides
#        and y sides that have a neighbor, and `modal` on the field P_4(xi)
#        is sqrt(hx hy) / 3, to 1e-11
#
# Checks: 25 on arrays (M3 4, J1 4, J2 2, J3 6, J4 1, Z1 5, O3 3) and 24 on
# the run (L7 four at each of four states, two more on the base mesh and one
# at the end; W7 2; J3 3): 49 in the process.
#
# At every state the file prints two `reading` lines: the label, the
# indicator, the element count, the least and the largest value and a digest
# of the bytes. It takes no time and prints no `time` line.
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`.
using Jexpresso
using JexpressoGlue
using SHA

const B53_MESH = get(ENV, "B53_MESH", "")
const B53_CASES = get(ENV, "B53_CASES", "")
const B53_CONTROL = get(ENV, "B53_CONTROL", "")
B53_MESH in ("periodic", "walled") || error("B53_MESH must be periodic or walled; it is \"$B53_MESH\"")
isfile(B53_CONTROL) || error("B53_CONTROL names no file: \"$B53_CONTROL\"")

# B4.1's file, and through it B3.2's and B3.1's: in host mode none of the
# three runs anything.
ENV["B41_MODE"] = "host"
ENV["B41_MESH"] = B53_MESH
ENV["B41_CASES"] = B53_CASES
include(joinpath(@__DIR__, "..", "bridge_b4", "b41_dry_run.jl"))

const B53_NAMES = ["modal", "face_jump"]
const B53_LABELS = ("base16", "refine1", "refine2", "refine3")
const B53_COUNTS = [16, 19, 31, 43]
# The bounds, each relative: a hand value on arrays; a hand value on the live
# mesh, where the mesh file's node round-off sets it; shuffled lists; the face
# jump of the solution against the solution's largest absolute value; `modal`
# on the peak's element against the largest `modal`; and `modal` on the
# peak's element against the peak times sqrt(hx hy).
const B53_TIGHT = 1e-14
const B53_LIVE = 1e-11
const B53_SHUFFLED = 1e-15
const B53_NOISE = 1e-12
const B53_PEAK = 1e-9
const B53_SIZE = 1e-2

# --- B5.2's control's pins ----------------------------------------------------------------

"The digests of B5.2's control's `value` lines on the solution, by (label, indicator)."
function b53_read_pins(path)
    pins = Dict{Tuple{String,String},String}()
    for text in eachline(path)
        fields = split(text, '\t')
        (length(fields) == 12 && fields[1] == "value" && fields[3] == "solution") || continue
        String(fields[2]) in B53_LABELS || continue
        pins[(String(fields[2]), String(fields[4]))] = String(fields[end])
    end
    wanted = length(B53_LABELS) * length(B53_NAMES)
    length(pins) == wanted ||
        error("The control's lines file holds $(length(pins)) value lines on the solution; the probe expects $wanted.")
    return pins
end
const B53_PINS = b53_read_pins(B53_CONTROL)

"The first sixteen hex digits of SHA-256 over a matrix's bytes: the control's digest."
b53_digest(matrix) = bytes2hex(sha256(collect(reinterpret(UInt8, vec(Matrix{Float64}(matrix))))))[1:16]

# --- Arrays made by hand ---------------------------------------------------------------------

"The LGL nodes and weights for 2 and for 5 nodes, written here and not read from the solver."
function b53_lgl(n)
    n == 2 && return [-1.0, 1.0], [1.0, 1.0]
    n == 5 || error("The probe types the LGL set for 2 and for 5 nodes; it was asked for $n.")
    root = sqrt(3 / 7)
    return [-1.0, -root, 0.0, root, 1.0], [0.1, 49 / 90, 32 / 45, 49 / 90, 0.1]
end

"The Legendre polynomial of degree 4, written out."
b53_p4(x) = (35 * x^4 - 30 * x^2 + 3) / 8

"""
Nodal values of one function per element: `values[e, i, j]` is the e-th
function at (nodes[i], nodes[j]), its first argument along x.
"""
function b53_values(nodes, functions...)
    n = length(nodes)
    values = Array{Float64,3}(undef, length(functions), n, n)
    for (e, f) in enumerate(functions)
        for j in 1:n, i in 1:n
            values[e, i, j] = f(nodes[i], nodes[j])
        end
    end
    return values
end

"The mortar's interpolation at 2 nodes, typed: half 1 is the upper half of the parent's side."
const B53_INTERP2 = cat([0.5 0.5; 0.0 1.0], [1.0 0.0; 0.5 0.5]; dims=3)

"""
The mortar's interpolation on `nodes`, from the Lagrange formula:
`interp[b, a, h]` is the a-th Lagrange polynomial at node b of half h, which
is (nodes[b] + 1) / 2 on the upper half, h = 1, and (nodes[b] - 1) / 2 on
the lower, h = 2.
"""
function b53_interp(nodes)
    n = length(nodes)
    interp = Array{Float64,3}(undef, n, n, 2)
    for (h, shift) in ((1, 1.0), (2, -1.0))
        for b in 1:n, a in 1:n
            x = (nodes[b] + shift) / 2
            value = 1.0
            for m in 1:n
                m == a || (value *= (x - nodes[m]) / (nodes[a] - nodes[m]))
            end
            interp[b, a, h] = value
        end
    end
    return interp
end

"No face: an empty list of either kind."
const B53_NONE = (Int[], Int[], Int[], Int[], Bool[])

"One conforming face: its two elements, each one's slice, and whether the second's trace is reversed."
b53_face(first, second, slice_first, slice_second, reversed) =
    ([first], [second], [slice_first], [slice_second], [reversed])

"Whether every entry of `got` is within `rtol`, relative, of the same entry of `want`."
b53_near(got, want, rtol) =
    length(got) == length(want) && all(k -> abs(got[k] - want[k]) <= rtol * abs(want[k]), eachindex(want))

"The glue's face jump, by its full name."
b53_jump(values, faces, mortars, interp, weights, hx, hy) =
    B31_G.face_jump_indicator(values, faces, mortars, interp, weights, hx, hy)

# --- J3: a 2:1 face, at any lattice --------------------------------------------------------------

"""
    b53_two_to_one(label, nodes, weights, interp)

J3, three checks. A parent, 2 by 2, is element 1 with the trace 1 + eta on
its x-max side. A child, 1 by 1, with value 0 is on the upper half of that
side, then on the lower half, then one on each: element 2 the upper and
element 3 the lower, with the conforming face between the two children
listed, the lower one's y-max on the upper one's y-min. Returns the reading
with the child listed on the lower half, which is also the upper instance
with its halves exchanged.
"""
function b53_two_to_one(label, nodes, weights, interp)
    parent = (x, y) -> 1 + y
    zero_field = (x, y) -> 0.0
    two = b53_values(nodes, parent, zero_field)
    three = b53_values(nodes, parent, zero_field, zero_field)
    upper = b53_jump(two, B53_NONE, ([2], [1], [1], [1], [2]), interp, weights, [2.0, 1.0], [2.0, 1.0])
    lower = b53_jump(two, B53_NONE, ([2], [1], [2], [1], [2]), interp, weights, [2.0, 1.0], [2.0, 1.0])
    both = b53_jump(three, b53_face(3, 2, 4, 3, false), ([2, 3], [1, 1], [1, 2], [1, 1], [2, 2]), interp, weights,
                    [2.0, 1.0, 1.0], [2.0, 1.0, 1.0])
    b31_check("J3", b53_near(upper, [1.5, 1.5], B53_TIGHT), label, "the_upper_child_gives_three_halves_on_both",
              repr(upper))
    b31_check("J3", b53_near(lower, [0.5, 0.5], B53_TIGHT), label, "the_lower_child_gives_one_half_on_both",
              repr(lower))
    b31_check("J3", b53_near(both, [1.0, 0.75, 0.25], B53_TIGHT), label,
              "both_children_give_one_three_quarters_and_one_quarter", repr(both))
    return lower
end

# --- M3, J1, J2, J3, J4, Z1 and O3, on arrays ------------------------------------------------------

"The 25 checks on arrays made by hand."
function b53_check_arrays()
    nodes2, weights2 = b53_lgl(2)
    nodes5, weights5 = b53_lgl(5)
    interp5 = b53_interp(nodes5)
    five = 1 / 10 + 7 * sqrt(21) / 90
    side = b53_face(1, 2, 2, 1, false)
    turned = b53_face(1, 2, 2, 1, true)

    # --- M3 ---
    # E1, 2 by 1, corner values 0, 1, 0, 3; E2, 1 by 1, corner values 2, 2, 5, 7:
    # the corners in the order (-,-), (+,-), (-,+), (+,+).
    pair2 = b53_values(nodes2, (x, y) -> 1 + x + 0.5 * y + 0.5 * x * y, (x, y) -> 4 + 0.5 * x + 2 * y + 0.5 * x * y)
    b31_record("the_pair_at_ngl_2", repr(pair2[1, :, :]), repr(pair2[2, :, :]))
    modal2 = B31_G.modal_indicator(pair2, nodes2, weights2, [2.0, 1.0], [1.0, 1.0])
    b31_check("M3", b53_near(modal2[1:1], [2 * sqrt(2) / 3], B53_TIGHT), "ngl2", "E1_gives_two_root_two_over_three",
              repr(modal2[1]))
    b31_check("M3", b53_near(modal2[2:2], [sqrt(13) / 3], B53_TIGHT), "ngl2", "E2_gives_root_thirteen_over_three",
              repr(modal2[2]))
    pair5 = b53_values(nodes5, (x, y) -> b53_p4(x), (x, y) -> 5 + x + 3 * b53_p4(y) + 2 * b53_p4(x) * b53_p4(y))
    modal5 = B31_G.modal_indicator(pair5, nodes5, weights5, [2.0, 1.0], [1.0, 1.0])
    b31_check("M3", b53_near(modal5[1:1], [sqrt(2) / 3], B53_TIGHT), "ngl5", "E1_gives_root_two_over_three",
              repr(modal5[1]))
    b31_check("M3", b53_near(modal5[2:2], [sqrt(85) / 9], B53_TIGHT), "ngl5", "E2_gives_root_eighty_five_over_nine",
              repr(modal5[2]))

    # --- J1 ---
    conf2 = b53_jump(pair2, side, B53_NONE, B53_INTERP2, weights2, [2.0, 1.0], [1.0, 1.0])
    b31_check("J1", b53_near(conf2, [1.5, 1.5], B53_TIGHT), "ngl2", "the_conforming_pair_gives_three_halves_on_both",
              repr(conf2))
    absolute = b53_values(nodes5, (x, y) -> y, (x, y) -> 0.0)
    abs5 = b53_jump(absolute, side, B53_NONE, interp5, weights5, [2.0, 1.0], [1.0, 1.0])
    b31_check("J1", b53_near(abs5, [five, five], B53_TIGHT), "ngl5", "an_x_face_gives_the_quadrature's_value",
              repr(abs5), repr(five))
    across = b53_values(nodes5, (x, y) -> x, (x, y) -> 0.0)
    yface5 = b53_jump(across, b53_face(1, 2, 4, 3, false), B53_NONE, interp5, weights5, [3.0, 3.0], [1.0, 2.0])
    b31_check("J1", b53_near(yface5, [five, five], B53_TIGHT), "ngl5", "a_y_face_gives_the_quadrature's_value",
              repr(yface5))
    continuous = b53_values(nodes5, (x, y) -> y, (x, y) -> y)
    cont5 = b53_jump(continuous, side, B53_NONE, interp5, weights5, [2.0, 1.0], [1.0, 1.0])
    b31_check("J1", all(==(0.0), cont5), "ngl5", "a_continuous_pair_gives_zero_exactly", repr(cont5))

    # --- J2 ---
    rev2 = b53_jump(pair2, turned, B53_NONE, B53_INTERP2, weights2, [2.0, 1.0], [1.0, 1.0])
    b31_check("J2", b53_near(rev2, [2.5, 2.5], B53_TIGHT), "ngl2", "a_reversed_face_gives_five_halves_on_both",
              repr(rev2))
    rev5 = b53_jump(continuous, turned, B53_NONE, interp5, weights5, [2.0, 1.0], [1.0, 1.0])
    b31_check("J2", b53_near(rev5, [2 * five, 2 * five], B53_TIGHT), "ngl5",
              "a_reversed_face_gives_twice_the_quadrature's_value", repr(rev5), repr(2 * five))

    # --- J3 ---
    exchanged2 = b53_two_to_one("ngl2", nodes2, weights2, B53_INTERP2)
    exchanged5 = b53_two_to_one("ngl5", nodes5, weights5, interp5)

    # --- J4 ---
    alone = b53_jump(b53_values(nodes5, (x, y) -> y), B53_NONE, B53_NONE, interp5, weights5, [2.0], [1.0])
    b31_check("J4", alone == [0.0], "ngl5", "an_element_in_no_list_reads_zero", repr(alone))

    # --- Z1: each planted input misses the hand value ---
    b31_check("Z1", !b53_near(exchanged2, [1.5, 1.5], B53_TIGHT), "ngl2", "the_halves_exchanged_miss_three_halves",
              repr(exchanged2))
    b31_check("Z1", !b53_near(exchanged5, [1.5, 1.5], B53_TIGHT), "ngl5", "the_halves_exchanged_miss_three_halves",
              repr(exchanged5))
    b31_check("Z1", !b53_near(rev2, [1.5, 1.5], B53_TIGHT), "ngl2", "the_flag_turned_over_misses_three_halves",
              repr(rev2))
    b31_check("Z1", !all(==(0.0), rev5), "ngl5", "the_flag_turned_over_misses_zero", repr(rev5))
    sliced = b53_jump(across, side, B53_NONE, interp5, weights5, [3.0, 3.0], [1.0, 2.0])
    b31_check("Z1", !b53_near(sliced, [five, five], B53_TIGHT), "ngl5",
              "an_x_slice_for_a_y_slice_misses_the_quadrature's_value", repr(sliced))

    # --- O3: three elements permuted ---
    # A parent and its two children with fields that leave no value at zero.
    # Position k of the permuted arrays holds the element at `order[k]`.
    values = b53_values(nodes5, (x, y) -> 1 + y + 0.3 * b53_p4(x), (x, y) -> 0.5 * x + b53_p4(y), (x, y) -> x * y)
    hx, hy = [2.0, 1.0, 1.0], [2.0, 1.0, 1.0]
    faces = b53_face(3, 2, 4, 3, false)
    mortars = ([2, 3], [1, 1], [1, 2], [1, 1], [2, 2])
    order = [3, 1, 2]
    place = invperm(order)
    moved = values[order, :, :]
    faces_moved = (place[faces[1]], place[faces[2]], faces[3], faces[4], faces[5])
    mortars_moved = (place[mortars[1]], place[mortars[2]], mortars[3], mortars[4], mortars[5])
    modal_here = B31_G.modal_indicator(values, nodes5, weights5, hx, hy)
    modal_moved = B31_G.modal_indicator(moved, nodes5, weights5, hx[order], hy[order])
    jump_here = b53_jump(values, faces, mortars, interp5, weights5, hx, hy)
    jump_moved = b53_jump(moved, faces_moved, mortars_moved, interp5, weights5, hx[order], hy[order])
    jump_shuffled = b53_jump(moved, faces_moved, map(reverse, mortars_moved), interp5, weights5, hx[order], hy[order])
    b31_record("the_three_elements'_readings", "modal", repr(modal_here), "face_jump", repr(jump_here))
    b31_check("O3", all(k -> modal_moved[k] === modal_here[order[k]], 1:3), "modal_keeps_its_bits_under_a_permutation",
              repr(modal_moved))
    b31_check("O3", all(k -> jump_moved[k] === jump_here[order[k]], 1:3),
              "face_jump_keeps_its_bits_with_the_lists_in_their_order", repr(jump_moved))
    b31_check("O3", b53_near(jump_shuffled, jump_here[order], B53_SHUFFLED),
              "face_jump_agrees_with_the_lists_shuffled", repr(jump_shuffled),
              "equal_bits", count(k -> jump_shuffled[k] === jump_here[order[k]], 1:3), "of", 3)
    return nothing
end

# --- L7: the reading at one state ---------------------------------------------------------------------

"""
    b53_reading(label, run)

L7 at one state, four checks: `modal` finite and above zero on every element,
`face_jump` at most `B53_NOISE` of the solution's largest absolute value, and
each one's digest B5.2's control's. Returns the solution element by element
and `modal` as a vector.
"""
function b53_reading(label, run)
    values = B31_G.solution_values(run.u, run.prob.p.mesh, 1)
    got = B31_G.compute_error(run, B53_NAMES, "scalar")
    modal, jump = vec(got[1]), vec(got[2])
    largest = maximum(abs, values)
    for (name, matrix) in zip(B53_NAMES, got)
        b31_line("reading", label, name, size(matrix, 1), repr(minimum(matrix)), repr(maximum(matrix)),
                 b53_digest(matrix))
    end
    b31_check("L7", all(x -> isfinite(x) && x > 0, modal), label, "modal_is_finite_and_above_zero_on_every_element",
              repr(minimum(modal)), repr(maximum(modal)))
    b31_check("L7", all(isfinite, jump) && maximum(jump) <= B53_NOISE * largest, label,
              "face_jump_is_noise_beside_the_solution", repr(maximum(jump)), repr(largest))
    for (name, matrix) in zip(B53_NAMES, got)
        found = b53_digest(matrix)
        pin = get(B53_PINS, (label, name), "no pin")
        b31_check("L7", found == pin, label, name, "the_digest_is_b52's_control's", found, pin)
    end
    b31_record("modal's_range_in_decades", label, round(log10(maximum(modal) / minimum(modal)); digits=1))
    return values, modal
end

"L7 on the base mesh, two checks: `modal` on the element that holds the solution's largest nodal value."
function b53_peak(run, values, modal)
    state = B31_G.mesh_state(run)
    peak = maximum(values)
    at = argmax(values)[1]
    holders = sort(unique(index[1] for index in findall(==(peak), values)))
    top = maximum(modal)
    extent = sqrt(state.h[at, 1] * state.h[at, 2])
    b31_record("the_peak", repr(peak), "on_element", at, "held_by", repr(holders), "modal_there", repr(modal[at]),
               "largest_modal", repr(top), "on_element", argmax(modal))
    b31_check("L7", abs(modal[at] - top) <= B53_PEAK * top, "base16",
              "modal_on_the_peak's_element_is_the_largest", repr(modal[at]), repr(top))
    b31_check("L7", modal[at] >= B53_SIZE * peak * extent, "base16",
              "modal_on_the_peak's_element_is_a_real_signal", repr(modal[at]), repr(B53_SIZE * peak * extent))
    return nothing
end

# --- W7: hand values through the registered functions, on the base mesh --------------------------------

"A field in each element's own coordinates: `f` of the node along x, the same on every element."
function b53_local_field(run, f)
    mesh = run.prob.p.mesh
    nelem, ngl = Int(mesh.nelem), Int(mesh.ngl)
    nodes = B31_G.solver_nodes(run.built.sem)
    values = Array{Float64,4}(undef, nelem, ngl, ngl, 1)
    for j in 1:ngl, i in 1:ngl, e in 1:nelem
        values[e, i, j, 1] = f(nodes[i])
    end
    return values
end

"W7, two checks."
function b53_live_hand(run)
    state = B31_G.mesh_state(run)
    n = state.n_active
    jump = vec(B31_G.reduce_errors(["face_jump"], "scalar", b53_local_field(run, x -> x), run; scalar_variable=1)[1])
    want_jump = Vector{Float64}(undef, n)
    for e in 1:n
        nx = count(face -> state.neighbors[e, face, 1] >= 0, 1:2)
        ny = count(face -> state.neighbors[e, face, 1] >= 0, 3:4)
        hx, hy = state.h[e, 1], state.h[e, 2]
        want_jump[e] = nx + ny > 0 ? 2 * nx * hy / (nx * hy + ny * hx) : 0.0
    end
    b31_record("the_paper_values_of_the_field_xi", repr(sort(unique(round.(want_jump; digits=12)))))
    b31_check("W7", b53_near(jump, want_jump, B53_LIVE), "base16",
              "face_jump_on_the_field_xi_is_the_paper_value_on_every_element",
              repr(maximum(abs.(jump .- want_jump) ./ want_jump)))
    modal = vec(B31_G.reduce_errors(["modal"], "scalar", b53_local_field(run, b53_p4), run; scalar_variable=1)[1])
    want_modal = Float64[sqrt(state.h[e, 1] * state.h[e, 2]) / 3 for e in 1:n]
    b31_check("W7", b53_near(modal, want_modal, B53_LIVE), "base16",
              "modal_on_the_field_p4_is_the_paper_value_on_every_element",
              repr(maximum(abs.(modal .- want_modal) ./ want_modal)), repr(want_modal[1]))
    return nothing
end

# --- The sequence -----------------------------------------------------------------------------------------

function b53_main()
    spec = B31_MESHES[B53_MESH]
    ENV["BRIDGE_MESH"] = string("./meshes/gmsh_grids/", spec.file)
    directory = joinpath(B53_CASES, B31_CASE)
    case = B31_G.load_case(directory; equations="AdvDiff", expected_tree=B31_TREE, expected_mesh_blob=spec.blob)
    freq = case.inputs[:amr_freq]
    b31_record("mesh_file", case.mesh_file)

    built = B31_G.build_mesh(case)
    B31_G.start_run(built)
    run = B31_G.reset_run(case; amr_freq=freq)

    # --- The base mesh ---
    values, modal = b53_reading("base16", run)
    b53_peak(run, values, modal)
    b53_live_hand(run)
    params = run.prob.p
    nodes = B31_G.solver_nodes(run.built.sem)
    weights, interp = B31_G.solver_weights(params), B31_G.solver_interp(params)
    if length(nodes) == 5
        b31_record("the_solver's_interp_against_the_lagrange_formula", repr(maximum(abs, interp .- b53_interp(nodes))))
    end
    b53_two_to_one("solver", nodes, weights, interp)
    counts = [B31_G.mesh_state(run).n_active]

    # --- B3.1's fixed point refined three times ---
    for number in 1:3
        before = B31_G.mesh_state(run)
        B31_G.apply_marks(run, b32_marks(before, 0, B31_POINT => 1))
        b53_reading("refine$number", run)
        push!(counts, B31_G.mesh_state(run).n_active)
    end
    final = B31_G.mesh_state(run)
    b31_check("L7", counts == B53_COUNTS && B31_G.mesh_epoch() == 4 && final.time == 0.0, "end",
              "four_states_at_the_initial_time_and_no_reading_raised_an_epoch", repr(counts), B31_G.mesh_epoch(),
              repr(final.time))
    return nothing
end

b31_record("b53_mesh", B53_MESH)
b31_record("control", B53_CONTROL)
isdir(joinpath(B53_CASES, B31_CASE)) || error("B53_CASES holds no $B31_CASE: \"$B53_CASES\"")
b53_check_arrays()
b53_main()
b31_line("result", "checks", B31_FAILED[] == 0 ? "OK" : "FAIL", B31_FAILED[])
b31_line("sequence_done")
