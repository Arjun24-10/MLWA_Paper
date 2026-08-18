"""Point the study directories at one copy of the raw graphs.

Three directories read raw data and each expects it beside itself:

  hetionet_study/hetionet     nodes, edges and metaedges
  classifier_study/hetionet   the same three files, for query construction and retrieval
  primekg_study/hetionet      the same three files, for the drug slice
  primekg_study/primekg       kg.csv
  webqsp_study/webqsp         the parquet splits

Rather than download or copy the graphs three times, keep one copy and run:

  python setup_data.py --data data

where data/ holds hetionet/, primekg/ and webqsp/.  Directory links are used where the
platform allows them: symlinks on Unix, and directory junctions on Windows, which do not
need administrator rights.  Where neither works the directory is copied and the cost is
reported.  Nothing is overwritten; an existing target is left alone and reported.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (study directory, name of the graph directory it expects to find beside itself)
WANTED = [
    ("hetionet_study", "hetionet"),
    ("classifier_study", "hetionet"),
    ("primekg_study", "hetionet"),
    ("primekg_study", "primekg"),
    ("webqsp_study", "webqsp"),
]


def link(src, dst):
    """Link src to dst, returning how it was done, or None if it could not be."""
    try:
        os.symlink(src, dst, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError, AttributeError):
        pass
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", dst, src],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            return "junction"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data",
                    help="directory holding hetionet/, primekg/ and webqsp/")
    ap.add_argument("--copy", action="store_true",
                    help="copy instead of linking, for filesystems that mangle links")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    if not os.path.isdir(root):
        sys.exit("%s does not exist. See the README for what to download into it." % root)

    missing, done = [], 0
    for study, graph in WANTED:
        src = os.path.join(root, graph)
        dst = os.path.join(HERE, study, graph)
        if not os.path.isdir(src):
            missing.append(src)
            continue
        if os.path.exists(dst):
            print("  have  %-18s %s" % (graph, dst))
            continue
        how = None if args.copy else link(src, dst)
        if how is None:
            print("  copy  %-18s %s (linking unavailable)" % (graph, dst))
            shutil.copytree(src, dst)
            how = "copy"
        else:
            print("  %-5s %-18s %s" % (how, graph, dst))
        done += 1

    for src in sorted(set(missing)):
        print("  ??    missing %s" % src)
    print("\n%d linked or copied, %d source directories missing" % (done, len(set(missing))))
    if missing:
        print("Download the missing graphs first; the README lists each source.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
