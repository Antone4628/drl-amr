# What the glue was verified against, and the check that a process runs on it.
#
# The check is of content, not of the commit: a clone can sit at the verified
# commit with an edited file, and at another commit with the same source. The
# two hashes of files and the hash of `src` are git's own, so each constant
# below can be compared in a terminal with `git rev-parse <commit>:<path>`.

"""
The Jexpresso commit the glue was verified at. Recorded for the reader and as
the base of a rebase's `git diff`; no code compares it.
"""
const VERIFIED_COMMIT = "0d48a80d1fdd11cbe60670602767e610fca9f4c0"

"""
The verified source, one `name => value` pair per field: git's tree hash of
`src`, git's blob hash of the two package files that live outside `src`, and
the two packages the glue reaches through Jexpresso, GridapP4est and
P4est_wrapper, each as Jexpresso's manifest pins it: by version and by the
name of its package directory.
"""
const VERIFIED = [
    "src" => "3173f034e6bbbf7aa619f9840ce99ac3e4d15f77",
    "problems/drivers.jl" => "3cd9c3d2616ddae07bee25b34138c9804192f4e3",
    "problems/AbstractEquations.jl" => "c52ddfc9ea1bce163f291abc7a2f8a988fbb7fd2",
    "GridapP4est version" => "0.3.11",
    "GridapP4est slug" => "qMapF",
    "P4est_wrapper version" => "0.2.5",
    "P4est_wrapper slug" => "J31xc",
]

"""
    fingerprint(root)

The same fields as `VERIFIED`, computed from the Jexpresso source under `root`
and from the GridapP4est and the P4est_wrapper this process loaded. A path
that does not exist gives the value `"missing"`.
"""
function fingerprint(root::AbstractString)
    tree(rel) = (p = joinpath(root, rel); isdir(p) ? tree_hex(p) : "missing")
    blob(rel) = (p = joinpath(root, rel); isfile(p) ? blob_hex(p) : "missing")
    return [
        "src" => tree("src"),
        "problems/drivers.jl" => blob("problems/drivers.jl"),
        "problems/AbstractEquations.jl" => blob("problems/AbstractEquations.jl"),
        "GridapP4est version" => string(gridapp4est_version()),
        "GridapP4est slug" => basename(gridapp4est_root()),
        "P4est_wrapper version" => string(p4est_wrapper_version()),
        "P4est_wrapper slug" => basename(p4est_wrapper_root()),
    ]
end

"""
    mismatches(observed, expected)

One line of text for each field in which the two lists differ, beginning with
the field's name; empty when they agree. The lists are compared pair by pair,
names included, so a field renamed, added or dropped on one side is reported.
"""
function mismatches(observed, expected)
    absent = "(absent)" => "(absent)"
    found = String[]
    for i in 1:max(length(observed), length(expected))
        o = i <= length(observed) ? observed[i] : absent
        e = i <= length(expected) ? expected[i] : absent
        o == e && continue
        if first(o) == first(e)
            push!(found, "$(first(e)): verified $(last(e)), found $(last(o))")
        else
            push!(found, "field $i: verified $(first(e)), found $(first(o))")
        end
    end
    return found
end

"""
The environment variable that turns a refused load into a warning. It is for
the sitting that verifies the glue again after the solver's source has moved,
and for nothing else.
"""
const UNVERIFIED_VARIABLE = "JEXPRESSO_GLUE_UNVERIFIED"

"""
    verify_source(root; expected=VERIFIED)

Throw unless the Jexpresso source under `root` and the loaded GridapP4est and
P4est_wrapper are the ones in `expected`. With `JEXPRESSO_GLUE_UNVERIFIED=1`
in the environment, warn with the same text and return.
"""
function verify_source(root::AbstractString; expected=VERIFIED)
    found = mismatches(fingerprint(root), expected)
    isempty(found) && return nothing
    message = string(
        "The Jexpresso source at ", root, " is not the source JexpressoGlue was verified against",
        " (commit ", VERIFIED_COMMIT, "):\n  ", join(found, "\n  "),
        "\nA file that git does not track, such as a .DS_Store under src, also changes the hash of src.",
    )
    if get(ENV, UNVERIFIED_VARIABLE, "") == "1"
        @warn string(message, "\nLoading anyway: ", UNVERIFIED_VARIABLE, "=1 is set.")
        return nothing
    end
    error(string(message, "\nTo load anyway while verifying again, set ", UNVERIFIED_VARIABLE, "=1."))
end