"""Compare frozen and current fields. Only temporary builds dump the field."""
from itertools import product
import math
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys


def insert_field(path, anchor, code):
    if not path.exists():
        return
    source = path.read_text()
    matches = list(re.finditer(anchor, source, re.MULTILINE))
    assert len(matches) == 1, (path, anchor)
    offset = matches[0].start()
    path.write_text("#include <cstdlib>\n#include <fstream>\n" +
                    source[:offset] + code + "\n" + source[offset:])


def prepare(source, target):
    target.mkdir()
    shutil.copy(source / "Makefile", target)
    for subdir in ("src", "include"):
        shutil.copytree(source / subdir, target / subdir)

    probe = Path(__file__).with_name("three_layer_cpu_probe.cpp").read_text()
    (target / "src/main.cpp").write_text(probe)
    optimized_main = target / "src/main_optimized.cpp"
    if optimized_main.is_file():
        optimized_main.write_text("#define WAVE_OPTIMIZED\n" + probe)
    gpu = """
    std::vector<double> field(grid.node_count);
    check(cudaMemcpy(field.data(), current, field.size()*sizeof(double),
                     cudaMemcpyDeviceToHost), "download test field");
    std::ofstream dump(std::getenv("WAVE_TEST_DUMP"), std::ios::binary);
    dump.write(reinterpret_cast<const char*>(field.data()), field.size()*sizeof(double));
    if (!dump) throw std::runtime_error("field dump failed");
"""
    insert_field(target / "src/wave_cuda.cu", r"^[ \t]*wave::PhaseTimer\s+error_timer\b", gpu)

    # Omit internal halos. Their staleness at exit can differ with the layer count.
    # Include physical faces, edges and corners in the comparison.
    for filename, anchor, setup, rank, shape, step, data, n in (
        ("wave_mpi.cpp", r"^[ \t]*const\s+double\s+exact_amp\b", "", "b.rank", "b", "b.at", "cur", "c.n"),
        ("wave_mpi_cuda.cu", r"^[ \t]*const\s+double\s+exact\s*=", """
    std::vector<double> field(count);
    check(cudaMemcpy(field.data(), current, count*sizeof(double),
                     cudaMemcpyDeviceToHost), "download test block");
""", "block.rank", "block", "shape.at", "field", "config.n"),
    ):
        code = setup + f"""
    std::ofstream dump(std::string(std::getenv("WAVE_TEST_DUMP")) + "." +
                       std::to_string({rank}), std::ios::binary);
    for (int i = 0; i < {shape}.extent[0]; ++i)
        for (int j = 0; j < {shape}.extent[1]; ++j)
            for (int k = 0; k < {shape}.extent[2]; ++k) {{
                const int global[] = {{{shape}.offset[0]+i, {shape}.offset[1]+j, {shape}.offset[2]+k}};
                const int local[] = {{i, j, k}};
                bool owned = true;
                for (int axis = 0; axis < 3; ++axis)
                    if ((local[axis] == 0 || local[axis] == {shape}.extent[axis]-1) &&
                        global[axis] != 0 && global[axis] != static_cast<int>({n}))
                        owned = false;
                if (owned)
                    dump.write(reinterpret_cast<const char*>(&{data}[{step}(i,j,k)]), sizeof(double));
            }}
    if (!dump) throw std::runtime_error("field dump failed");
"""
        insert_field(target / "src" / filename, anchor, code)


def read_field(prefix, ranks):
    names = [Path(f"{prefix}.{rank}") for rank in range(ranks)] if ranks else [prefix]
    return [value for path in names for (value,) in struct.iter_unpack("=d", path.read_bytes())]


def verify(kind, before, after, out):
    out.mkdir()
    whole = [("wave_solver_serial", 1), ("wave_solver", 4),
             ("wave_solver_opt", 1), ("wave_solver_opt", 4)]
    distributed = [("wave_solver_mpi_pure", 1), ("wave_solver_mpi", 2)]
    if kind == "gpu":
        whole = [("wave_solver_cuda", 0)]
        distributed = [("wave_solver_mpi_cuda", 0)]

    shapes = [(8, "1x1x1"), (4, "2x1x1"), (4, "1x2x1"), (4, "1x1x2")]
    cases = [(name, threads, 8, "") for name, threads in whole]
    cases += [(name, threads, n, dims) for (name, threads), (n, dims) in product(distributed, shapes)]
    for (name, threads, n, dims), steps in product(cases, (1, 2, 3, 20)):
        ranks = (1 if dims == "1x1x1" else 2) if dims else 0
        prefix = out / f"{name}-{threads}-{n}-{dims or 'whole'}-k{steps}"
        launch = ["mpirun", "--hostfile", os.environ["MPI_HOSTFILE"], "-np", str(ranks),
                  "--map-by", f"slot:PE={max(1, threads)}", "--bind-to", "core"] if dims else []
        args = ["--n", str(n), "--lx", "1", "--ly", "1.3", "--lz", "2",
                "--steps", str(steps), "--time", repr(0.01 * steps), "--verify"]
        if threads:
            args += ["--threads", str(threads)]
        if dims:
            args += ["--dims", dims]
        if kind == "gpu":
            args += ["--verify-steps"]
            if dims:
                args += ["--verify-reference", "--halo-transfer", "pinned"]
        fields, errors = [], []
        for label, directory in (("before", before), ("after", after)):
            dump = Path(f"{prefix}.{label}")
            cmd = launch + [str(directory / name)] + args
            result = subprocess.run(cmd, check=True, text=True, capture_output=True,
                                    env=dict(os.environ, WAVE_TEST_DUMP=str(dump)))
            Path(f"{dump}.stdout").write_text(result.stdout)
            Path(f"{dump}.stderr").write_text(result.stderr)
            fields.append(read_field(dump, ranks))
            errors.append(float(next(line.split("=", 1)[1] for line in result.stdout.splitlines()
                                     if line.startswith("max_absolute_error="))))
        assert all(len(field) == (n+1)**3 for field in fields)
        assert all(math.isfinite(value) for field in fields for value in field)
        maximum = max(abs(a-b) for a, b in zip(*fields))
        assert maximum <= 5e-14 and abs(errors[0]-errors[1]) <= 5e-14, (prefix, maximum, errors)
        print(f"PASS {prefix.name} nodes={len(fields[0])} max_field={maximum:.17g} "
              f"error_before={errors[0]:.17g} error_after={errors[1]:.17g}", flush=True)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "prepare":
        prepare(*map(Path, args))
    elif command in ("cpu", "gpu"):
        verify(command, *[Path(arg).resolve() for arg in args])
    else:
        sys.exit("expected prepare, cpu or gpu")
