# Every name the glue reaches inside Jexpresso, GridapP4est, P4est_wrapper or
# Pkg is reached in this file and in no other (the solver contract v2, section
# 8, condition 1). The rest of the package calls the functions defined here.
# A function added here that repeats or calls solver source is added to the
# rebase twin-drift list with the file it lives in.
#
# Reached so far: the two packages' directories and versions, and Pkg's git
# hashes. No solver function yet.

"The root directory of the Jexpresso source this process loaded."
jexpresso_root() = pkgdir(Jexpresso)

"The version of GridapP4est that Jexpresso loaded."
gridapp4est_version() = pkgversion(Jexpresso.GridapP4est)

"The package directory of the GridapP4est that Jexpresso loaded."
gridapp4est_root() = pkgdir(Jexpresso.GridapP4est)

"Git's hash of a directory's content, as `git rev-parse <commit>:<directory>` prints it."
tree_hex(path::AbstractString) = bytes2hex(Pkg.GitTools.tree_hash(path))

"Git's hash of one file's content, as `git rev-parse <commit>:<file>` prints it."
blob_hex(path::AbstractString) = bytes2hex(Pkg.GitTools.blob_hash(path))